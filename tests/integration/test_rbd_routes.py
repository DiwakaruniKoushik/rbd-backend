"""
Route-tier tests for app/api/v1/rbd.py — first tier to also exercise the loader
module (_refs tree-walk, load_groups).

GET /rbd  : derives the RBD live from groups. Only dist-bearing components are
            included; each group gets members, n, and a block_mttf. source="groups".
PUT /rbd  : validates the posted RBD via _refs against the KNOWN (dist-bearing)
            component ids — 422 if any ref is unknown. Upserts (replace-on-save).

Fixtures: `client`, `db`.
"""

import pytest
from bson import ObjectId

from tests.conftest import PREFIX


async def _analysis(client, project_id="proj-1"):
    r = await client.post(f"{PREFIX}/projects/{project_id}/analyses",
                          json={"project_id": project_id, "name": "host"})
    return r.json()["analysis"]["id"]


async def _component(client, aid, name, fit=80, **extra):
    body = {"name": name, "lambda_fit": fit, **extra}
    r = await client.post(f"{PREFIX}/analyses/{aid}/components", json=body)
    return r.json()["component"]["id"]


async def _incomplete_component(client, aid, name):
    # no lambda_fit → dist is None → excluded from the RBD id-set
    r = await client.post(f"{PREFIX}/analyses/{aid}/components", json={"name": name})
    assert r.json()["component"]["incomplete"] is True
    return r.json()["component"]["id"]


async def _group(client, aid, member_ids, name="g", type="parallel", k=1, beta=0.0):
    r = await client.post(f"{PREFIX}/analyses/{aid}/groups",
                          json={"name": name, "type": type, "k": k, "beta": beta,
                                "member_ids": member_ids})
    return r.json()["group"]["id"]


# ==========================================================================
# GET — derive from groups
# ==========================================================================
async def test_get_rbd_series_of_ungrouped(client):
    aid = await _analysis(client)
    await _component(client, aid, "A", 100)
    await _component(client, aid, "B", 200)
    r = await client.get(f"{PREFIX}/analyses/{aid}/rbd")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["source"] == "groups"
    assert len(body["components"]) == 2
    # two ungrouped dist-bearing comps → series backbone
    assert body["rbd"]["type"] == "series"
    assert {c["type"] for c in body["rbd"]["children"]} == {"component"}


async def test_get_rbd_includes_group_block_with_mttf(client):
    aid = await _analysis(client)
    backbone = await _component(client, aid, "Ctrl", 80)
    sa = await _component(client, aid, "Sensor A", 80)
    sb = await _component(client, aid, "Sensor B", 80)
    gid = await _group(client, aid, [sa, sb], name="Sensors", type="parallel", beta=0.05)

    r = await client.get(f"{PREFIX}/analyses/{aid}/rbd")
    body = r.json()
    # the group appears with 2 members, n=2, a numeric block MTTF
    grp = next(g for g in body["groups"] if g["id"] == gid)
    assert grp["n"] == 2
    assert grp["mttf_hours"] is not None and grp["mttf_hours"] > 0
    # derived RBD is a series of [Ctrl component, group block]
    assert body["rbd"]["type"] == "series"
    child_types = {c["type"] for c in body["rbd"]["children"]}
    assert "component" in child_types
    assert ("koon" in child_types or "parallel" in child_types)


async def test_get_rbd_excludes_incomplete_components(client):
    aid = await _analysis(client)
    good = await _component(client, aid, "Good", 100)
    await _incomplete_component(client, aid, "NoRate")
    r = await client.get(f"{PREFIX}/analyses/{aid}/rbd")
    body = r.json()
    # only the dist-bearing component is present
    assert len(body["components"]) == 1
    assert body["components"][0]["id"] == good


async def test_get_rbd_empty_analysis(client):
    aid = await _analysis(client)
    r = await client.get(f"{PREFIX}/analyses/{aid}/rbd")
    body = r.json()
    assert body["rbd"] is None
    assert body["components"] == []
    assert body["groups"] == []


async def test_get_rbd_group_all_members_distless_mttf_none(client, db):
    aid = await _analysis(client)
    # two incomplete comps, then hand-wire them into a group via group_id
    c1 = await _incomplete_component(client, aid, "X")
    c2 = await _incomplete_component(client, aid, "Y")
    gid = await _group(client, aid, [c1, c2], name="empty-dist")
    r = await client.get(f"{PREFIX}/analyses/{aid}/rbd")
    body = r.json()
    # distless members are filtered from `components`, so the group has no
    # dist-bearing members → block_mttf receives [] → mttf_hours is None
    grp = next(g for g in body["groups"] if g["id"] == gid)
    assert grp["mttf_hours"] is None


# ==========================================================================
# PUT — ref validation + upsert
# ==========================================================================
async def test_put_valid_rbd_stored(client, db):
    aid = await _analysis(client)
    a = await _component(client, aid, "A", 100)
    b = await _component(client, aid, "B", 200)
    rbd = {"type": "series", "children": [
        {"type": "component", "ref": a}, {"type": "component", "ref": b}]}
    r = await client.put(f"{PREFIX}/analyses/{aid}/rbd", json={"rbd": rbd})
    assert r.status_code == 200, r.text
    assert r.json()["source"] == "stored"
    assert r.json()["rbd"] == rbd
    doc = await db.reliability_rbd.find_one({"analysis_id": aid})
    assert doc["rbd"] == rbd


async def test_put_unknown_ref_422(client):
    aid = await _analysis(client)
    a = await _component(client, aid, "A", 100)
    rbd = {"type": "series", "children": [
        {"type": "component", "ref": a},
        {"type": "component", "ref": str(ObjectId())}]}   # bogus id
    r = await client.put(f"{PREFIX}/analyses/{aid}/rbd", json={"rbd": rbd})
    assert r.status_code == 422
    assert "unknown components" in r.json()["detail"]


async def test_put_distless_ref_is_unknown_422(client):
    aid = await _analysis(client)
    good = await _component(client, aid, "Good", 100)
    distless = await _incomplete_component(client, aid, "NoRate")
    # the id-set is built from dist-bearing comps only → distless id is "unknown"
    rbd = {"type": "series", "children": [
        {"type": "component", "ref": good},
        {"type": "component", "ref": distless}]}
    r = await client.put(f"{PREFIX}/analyses/{aid}/rbd", json={"rbd": rbd})
    assert r.status_code == 422


async def test_put_upsert_replaces(client, db):
    aid = await _analysis(client)
    a = await _component(client, aid, "A", 100)
    b = await _component(client, aid, "B", 200)
    rbd1 = {"type": "component", "ref": a}
    rbd2 = {"type": "series", "children": [
        {"type": "component", "ref": a}, {"type": "component", "ref": b}]}
    await client.put(f"{PREFIX}/analyses/{aid}/rbd", json={"rbd": rbd1})
    await client.put(f"{PREFIX}/analyses/{aid}/rbd", json={"rbd": rbd2})
    # exactly one stored doc (unique index on analysis_id), holding the latest
    assert await db.reliability_rbd.count_documents({"analysis_id": aid}) == 1
    doc = await db.reliability_rbd.find_one({"analysis_id": aid})
    assert doc["rbd"] == rbd2


async def test_put_missing_analysis_404(client):
    r = await client.put(f"{PREFIX}/analyses/{ObjectId()}/rbd",
                         json={"rbd": {"type": "component", "ref": str(ObjectId())}})
    assert r.status_code == 404


async def test_put_invalid_oid_400(client):
    r = await client.put(f"{PREFIX}/analyses/not-an-oid/rbd",
                         json={"rbd": {"type": "component", "ref": "x"}})
    assert r.status_code == 400


async def test_put_nested_koon_refs_validated(client):
    aid = await _analysis(client)
    a = await _component(client, aid, "A", 100)
    b = await _component(client, aid, "B", 100)
    c = await _component(client, aid, "C", 100)
    # nested block: _refs must recurse into koon children
    rbd = {"type": "series", "children": [
        {"type": "component", "ref": a},
        {"type": "koon", "k": 1, "children": [
            {"type": "component", "ref": b}, {"type": "component", "ref": c}]},
    ]}
    r = await client.put(f"{PREFIX}/analyses/{aid}/rbd", json={"rbd": rbd})
    assert r.status_code == 200, r.text