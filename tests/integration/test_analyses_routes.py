"""
Route-tier tests for app/api/v1/analyses.py.

Uses the conftest fixtures proven by the smoke test: Mongo testcontainer (`db`),
ASGI client with auth bypassed + webhook silenced (`client`). Assertions are on
DB state and response bodies — the webhook is a no-op here (it gets its own test
in test_webhook_helper.py), so these tests stay about the route.

Covered:
  - create / get / list / patch (name + config dotted $set) / delete
  - _format output shape (stringified id, ISO timestamps, merged config)
  - 404 on missing id, 400 on malformed ObjectId
  - delete cascade across CHILD_COLLECTIONS, scoped to the one analysis
  - seed-dcu: components + group wiring + life-data + status flip
"""

import pytest
from bson import ObjectId

from tests.conftest import PREFIX

# the child collections delete_analysis / seed-dcu clear (mirror of the route const)
CHILD_COLLECTIONS = [
    "reliability_components",
    "reliability_groups",
    "reliability_rbd",
    "reliability_life_data",
    "reliability_bom_files",
    "reliability_bom_mappings",
    "reliability_results",
]


async def _create(client, project_id="proj-1", name="A1"):
    r = await client.post(f"{PREFIX}/projects/{project_id}/analyses",
                          json={"project_id": project_id, "name": name})
    assert r.status_code == 201, r.text
    return r.json()["analysis"]


# ==========================================================================
# create
# ==========================================================================
async def test_create_defaults_and_shape(client):
    a = await _create(client, name="DCU")
    assert a["project_id"] == "proj-1"
    assert a["name"] == "DCU"
    assert a["status"] == "draft"
    # DEFAULT_CONFIG applied
    assert a["config"] == {"fleet": 4800, "warranty_years": 2.0,
                           "hours_per_day": 20.0, "cost_per_claim": 1500.0}
    # _format shape: id is a str, timestamps are ISO strings
    assert isinstance(a["id"], str) and ObjectId.is_valid(a["id"])
    assert "T" in a["created_at"] and "T" in a["updated_at"]


async def test_create_persists_created_by(client, db):
    a = await _create(client)
    doc = await db.reliability_analyses.find_one({"_id": ObjectId(a["id"])})
    assert doc["created_by"] == "tester@slikworks.dev"   # from the auth override


async def test_create_default_name_when_omitted(client):
    # CreateAnalysisRequest.name defaults to "Untitled Reliability Analysis"
    r = await client.post(f"{PREFIX}/projects/p/analyses", json={"project_id": "p"})
    assert r.status_code == 201, r.text
    assert r.json()["analysis"]["name"] == "Untitled Reliability Analysis"


# ==========================================================================
# get / list
# ==========================================================================
async def test_get_roundtrip(client):
    a = await _create(client, name="Fetch me")
    r = await client.get(f"{PREFIX}/analyses/{a['id']}")
    assert r.status_code == 200, r.text
    assert r.json()["analysis"]["id"] == a["id"]
    assert r.json()["analysis"]["name"] == "Fetch me"


async def test_get_missing_404(client):
    r = await client.get(f"{PREFIX}/analyses/{ObjectId()}")
    assert r.status_code == 404
    assert r.json()["detail"] == "Reliability analysis not found"


async def test_get_invalid_objectid_400(client):
    r = await client.get(f"{PREFIX}/analyses/not-an-oid")
    assert r.status_code == 400
    assert r.json()["detail"] == "Invalid analysis ID"


async def test_list_scoped_to_project_and_sorted(client, db):
    await _create(client, project_id="pA", name="A-first")
    await _create(client, project_id="pA", name="A-second")
    await _create(client, project_id="pB", name="B-only")

    r = await client.get(f"{PREFIX}/projects/pA/analyses")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 2
    assert {a["name"] for a in body["analyses"]} == {"A-first", "A-second"}
    # sorted by updated_at desc → most-recently-created first
    assert body["analyses"][0]["name"] == "A-second"


async def test_list_empty_project(client):
    r = await client.get(f"{PREFIX}/projects/nobody/analyses")
    assert r.status_code == 200
    assert r.json() == {"analyses": [], "total": 0}


# ==========================================================================
# patch
# ==========================================================================
async def test_patch_name_only(client):
    a = await _create(client, name="Old")
    r = await client.patch(f"{PREFIX}/analyses/{a['id']}", json={"name": "New"})
    assert r.status_code == 200, r.text
    assert r.json()["analysis"]["name"] == "New"
    # config untouched → still defaults
    assert r.json()["analysis"]["config"]["fleet"] == 4800


async def test_patch_config_partial_keeps_other_defaults(client):
    a = await _create(client)
    r = await client.patch(f"{PREFIX}/analyses/{a['id']}",
                           json={"config": {"fleet": 1000, "cost_per_claim": 2500}})
    assert r.status_code == 200, r.text
    cfg = r.json()["analysis"]["config"]
    assert cfg["fleet"] == 1000
    assert cfg["cost_per_claim"] == 2500
    # untouched keys still at DEFAULT_CONFIG (dotted $set, not whole-doc replace)
    assert cfg["warranty_years"] == 2.0
    assert cfg["hours_per_day"] == 20.0


async def test_patch_config_dotted_set_does_not_clobber_doc(client, db):
    a = await _create(client)
    await client.patch(f"{PREFIX}/analyses/{a['id']}", json={"config": {"fleet": 777}})
    doc = await db.reliability_analyses.find_one({"_id": ObjectId(a["id"])})
    # the stored config dict retains all four keys, only fleet changed
    assert doc["config"]["fleet"] == 777
    assert set(doc["config"].keys()) == {"fleet", "warranty_years", "hours_per_day", "cost_per_claim"}


async def test_patch_updates_timestamp(client, db):
    a = await _create(client)
    before = await db.reliability_analyses.find_one({"_id": ObjectId(a["id"])})
    await client.patch(f"{PREFIX}/analyses/{a['id']}", json={"name": "bumped"})
    after = await db.reliability_analyses.find_one({"_id": ObjectId(a["id"])})
    assert after["updated_at"] >= before["updated_at"]
    assert after["created_at"] == before["created_at"]   # created_at not touched


async def test_patch_missing_404(client):
    r = await client.patch(f"{PREFIX}/analyses/{ObjectId()}", json={"name": "x"})
    assert r.status_code == 404


# ==========================================================================
# delete + cascade
# ==========================================================================
async def test_delete_removes_analysis(client, db):
    a = await _create(client)
    r = await client.delete(f"{PREFIX}/analyses/{a['id']}")
    assert r.status_code == 200
    assert r.json()["analysis_id"] == a["id"]
    assert await db.reliability_analyses.find_one({"_id": ObjectId(a["id"])}) is None


async def test_delete_missing_404(client):
    r = await client.delete(f"{PREFIX}/analyses/{ObjectId()}")
    assert r.status_code == 404


async def test_delete_cascades_children_scoped(client, db):
    keep = await _create(client, name="keep")
    doomed = await _create(client, name="doomed")

    # seed one child doc per collection for BOTH analyses (analysis_id is a str)
    for aid in (keep["id"], doomed["id"]):
        for coll in CHILD_COLLECTIONS:
            await db[coll].insert_one({"analysis_id": aid, "marker": aid})

    r = await client.delete(f"{PREFIX}/analyses/{doomed['id']}")
    assert r.status_code == 200

    for coll in CHILD_COLLECTIONS:
        # doomed's children gone
        assert await db[coll].count_documents({"analysis_id": doomed["id"]}) == 0
        # keep's children survive → delete was scoped by analysis_id
        assert await db[coll].count_documents({"analysis_id": keep["id"]}) == 1


# ==========================================================================
# seed-dcu
# ==========================================================================
async def test_seed_dcu_populates_everything(client, db):
    a = await _create(client, name="seed target")
    r = await client.post(f"{PREFIX}/analyses/{a['id']}/seed-dcu")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["components"] == 5

    # 5 components created for this analysis
    comps = [c async for c in db.reliability_components.find({"analysis_id": a["id"]})]
    assert len(comps) == 5

    # exactly one group, of type parallel/k=1 with the seed's beta
    groups = [g async for g in db.reliability_groups.find({"analysis_id": a["id"]})]
    assert len(groups) == 1
    grp = groups[0]
    assert grp["type"] == "parallel" and grp["k"] == 1
    gid = str(grp["_id"])

    # the two sensors share that group_id; the other 3 are ungrouped
    grouped = [c for c in comps if c.get("group_id") == gid]
    assert len(grouped) == 2
    assert {c["name"] for c in grouped} == {"Position Sensor A", "Position Sensor B"}
    assert sum(1 for c in comps if c.get("group_id") is None) == 3

    # life-data stored for the Motor Driver (id echoed in the response)
    drv_id = body["drv_component_id"]
    ld = await db.reliability_life_data.find_one({"analysis_id": a["id"], "component_id": drv_id})
    assert ld is not None and len(ld["records"]) > 0
    # drv id resolves to a real component named Motor Driver
    drv = await db.reliability_components.find_one({"_id": ObjectId(drv_id)})
    assert drv["name"] == "Motor Driver"

    # status flipped to ready
    doc = await db.reliability_analyses.find_one({"_id": ObjectId(a["id"])})
    assert doc["status"] == "ready"


async def test_seed_dcu_missing_analysis_404(client):
    r = await client.post(f"{PREFIX}/analyses/{ObjectId()}/seed-dcu")
    assert r.status_code == 404


async def test_seed_dcu_twice_clears_prior_children(client, db):
    a = await _create(client)
    await client.post(f"{PREFIX}/analyses/{a['id']}/seed-dcu")
    await client.post(f"{PREFIX}/analyses/{a['id']}/seed-dcu")
    # still exactly 5 components + 1 group (prior children cleared on re-seed)
    assert await db.reliability_components.count_documents({"analysis_id": a["id"]}) == 5
    assert await db.reliability_groups.count_documents({"analysis_id": a["id"]}) == 1
    assert await db.reliability_life_data.count_documents({"analysis_id": a["id"]}) == 1