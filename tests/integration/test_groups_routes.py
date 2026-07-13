"""
Route-tier tests for app/api/v1/groups.py.

A group gathers 2+ components (tracked by component.group_id) into a k-out-of-n
block with a common-cause beta. The value here is:
  - _clean_type / _clean_beta clamping (beta 0..0.99, type -> parallel|koon)
  - _format k-normalization (parallel always k=1; koon clamped to member count n)
  - membership lifecycle: create assigns, patch full-replaces, delete ungroups
  - _assign is analysis-scoped (won't claim another analysis's components)

Fixtures: `client`, `db`.
"""

import pytest
from bson import ObjectId

from tests.conftest import PREFIX


async def _analysis(client, project_id="proj-1"):
    r = await client.post(f"{PREFIX}/projects/{project_id}/analyses",
                          json={"project_id": project_id, "name": "host"})
    return r.json()["analysis"]["id"]


async def _component(client, aid, name, fit=80):
    r = await client.post(f"{PREFIX}/analyses/{aid}/components",
                          json={"name": name, "lambda_fit": fit})
    return r.json()["component"]["id"]


async def _group(client, aid, **body):
    return await client.post(f"{PREFIX}/analyses/{aid}/groups", json=body)


# ==========================================================================
# create — type/beta/k normalization
# ==========================================================================
async def test_create_parallel_always_k1(client):
    aid = await _analysis(client)
    a = await _component(client, aid, "A")
    b = await _component(client, aid, "B")
    r = await _group(client, aid, name="Sensors", type="parallel", k=3, beta=0.05,
                     member_ids=[a, b])
    assert r.status_code == 201, r.text
    g = r.json()["group"]
    assert g["type"] == "parallel"
    assert g["k"] == 1            # parallel forced to k=1 regardless of input
    assert g["n"] == 2
    assert g["beta"] == 0.05
    assert {m["id"] for m in g["members"]} == {a, b}


async def test_create_koon_k_clamped_to_member_count(client):
    aid = await _analysis(client)
    a = await _component(client, aid, "A")
    b = await _component(client, aid, "B")
    # k=5 but only 2 members → _format reports k=2
    r = await _group(client, aid, name="koon", type="koon", k=5, member_ids=[a, b])
    g = r.json()["group"]
    assert g["type"] == "koon"
    assert g["k"] == 2 and g["n"] == 2


async def test_create_koon_k_floored_to_one(client):
    aid = await _analysis(client)
    a = await _component(client, aid, "A")
    b = await _component(client, aid, "B")
    r = await _group(client, aid, name="koon", type="koon", k=0, member_ids=[a, b])
    assert r.json()["group"]["k"] == 1


async def test_create_invalid_type_becomes_parallel(client):
    aid = await _analysis(client)
    r = await _group(client, aid, name="weird", type="mesh", member_ids=[])
    assert r.json()["group"]["type"] == "parallel"


async def test_create_beta_clamped_low_and_high(client):
    aid = await _analysis(client)
    r_lo = await _group(client, aid, name="lo", beta=-0.5, member_ids=[])
    assert r_lo.json()["group"]["beta"] == 0.0
    r_hi = await _group(client, aid, name="hi", beta=2.0, member_ids=[])
    assert r_hi.json()["group"]["beta"] == 0.99


async def test_create_assigns_group_id_to_members(client, db):
    aid = await _analysis(client)
    a = await _component(client, aid, "A")
    b = await _component(client, aid, "B")
    r = await _group(client, aid, name="g", member_ids=[a, b])
    gid = r.json()["group"]["id"]
    for cid in (a, b):
        doc = await db.reliability_components.find_one({"_id": ObjectId(cid)})
        assert doc["group_id"] == gid


async def test_create_ignores_cross_analysis_members(client, db):
    aid1 = await _analysis(client, "p1")
    aid2 = await _analysis(client, "p2")
    a = await _component(client, aid1, "A")
    foreign = await _component(client, aid2, "Foreign")
    # try to add a component from a DIFFERENT analysis
    r = await _group(client, aid1, name="g", member_ids=[a, foreign])
    g = r.json()["group"]
    # _assign is scoped by analysis_id → foreign is not claimed
    assert {m["id"] for m in g["members"]} == {a}
    foreign_doc = await db.reliability_components.find_one({"_id": ObjectId(foreign)})
    assert foreign_doc.get("group_id") is None


async def test_create_on_missing_analysis_404(client):
    r = await client.post(f"{PREFIX}/analyses/{ObjectId()}/groups", json={"name": "x"})
    assert r.status_code == 404


# ==========================================================================
# list
# ==========================================================================
async def test_list_groups_scoped(client):
    aid = await _analysis(client)
    await _group(client, aid, name="g1", member_ids=[])
    await _group(client, aid, name="g2", member_ids=[])
    r = await client.get(f"{PREFIX}/analyses/{aid}/groups")
    assert r.status_code == 200
    assert {g["name"] for g in r.json()["groups"]} == {"g1", "g2"}


# ==========================================================================
# patch — full membership replacement + type/k rules
# ==========================================================================
async def test_patch_member_ids_full_replacement(client, db):
    aid = await _analysis(client)
    a = await _component(client, aid, "A")
    b = await _component(client, aid, "B")
    c = await _component(client, aid, "C")
    r = await _group(client, aid, name="g", member_ids=[a, b, c])
    gid = r.json()["group"]["id"]

    # replace {a,b,c} with {a,c} → b must be ungrouped
    r2 = await client.patch(f"{PREFIX}/groups/{gid}", json={"member_ids": [a, c]})
    assert r2.status_code == 200, r2.text
    assert {m["id"] for m in r2.json()["group"]["members"]} == {a, c}

    b_doc = await db.reliability_components.find_one({"_id": ObjectId(b)})
    assert b_doc["group_id"] is None       # dropped member ungrouped
    a_doc = await db.reliability_components.find_one({"_id": ObjectId(a)})
    assert a_doc["group_id"] == gid         # retained member still points at group


async def test_patch_type_parallel_to_koon_carries_k(client):
    aid = await _analysis(client)
    a = await _component(client, aid, "A")
    b = await _component(client, aid, "B")
    r = await _group(client, aid, name="g", type="parallel", member_ids=[a, b])
    gid = r.json()["group"]["id"]
    r2 = await client.patch(f"{PREFIX}/groups/{gid}", json={"type": "koon", "k": 2})
    g = r2.json()["group"]
    assert g["type"] == "koon" and g["k"] == 2


async def test_patch_type_to_parallel_forces_k1(client):
    aid = await _analysis(client)
    a = await _component(client, aid, "A")
    b = await _component(client, aid, "B")
    r = await _group(client, aid, name="g", type="koon", k=2, member_ids=[a, b])
    gid = r.json()["group"]["id"]
    r2 = await client.patch(f"{PREFIX}/groups/{gid}", json={"type": "parallel"})
    assert r2.json()["group"]["k"] == 1   # switching to parallel forces k=1


async def test_patch_beta_clamped(client):
    aid = await _analysis(client)
    r = await _group(client, aid, name="g", member_ids=[])
    gid = r.json()["group"]["id"]
    r2 = await client.patch(f"{PREFIX}/groups/{gid}", json={"beta": 5.0})
    assert r2.json()["group"]["beta"] == 0.99


async def test_patch_name_only_keeps_members(client):
    aid = await _analysis(client)
    a = await _component(client, aid, "A")
    b = await _component(client, aid, "B")
    r = await _group(client, aid, name="old", member_ids=[a, b])
    gid = r.json()["group"]["id"]
    # patch without member_ids → membership untouched
    r2 = await client.patch(f"{PREFIX}/groups/{gid}", json={"name": "new"})
    g = r2.json()["group"]
    assert g["name"] == "new"
    assert {m["id"] for m in g["members"]} == {a, b}


async def test_patch_missing_group_404(client):
    r = await client.patch(f"{PREFIX}/groups/{ObjectId()}", json={"name": "x"})
    assert r.status_code == 404


# ==========================================================================
# delete — ungroups members, then removes the group
# ==========================================================================
async def test_delete_ungroups_members(client, db):
    aid = await _analysis(client)
    a = await _component(client, aid, "A")
    b = await _component(client, aid, "B")
    r = await _group(client, aid, name="g", member_ids=[a, b])
    gid = r.json()["group"]["id"]

    r2 = await client.delete(f"{PREFIX}/groups/{gid}")
    assert r2.status_code == 200
    assert r2.json()["group_id"] == gid

    # group gone
    assert await db.reliability_groups.find_one({"_id": ObjectId(gid)}) is None
    # members survive as components, ungrouped
    for cid in (a, b):
        doc = await db.reliability_components.find_one({"_id": ObjectId(cid)})
        assert doc is not None
        assert doc["group_id"] is None


async def test_delete_missing_group_404(client):
    r = await client.delete(f"{PREFIX}/groups/{ObjectId()}")
    assert r.status_code == 404