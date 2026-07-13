"""
Route-tier tests for app/api/v1/field_update.py — Step 5 in-field updates.

Three endpoints:
  POST /life-data     : upsert (replace_one) life/field records for a component
  GET  /life-data     : read them back
  POST /field-update  : count-mode (observed n/units/hours) OR life-mode (stored
                        Weibull data) recompute; apply=True persists the re-fitted
                        dist onto the component.

The engine math (weibull_mle, apply_field_update*) is pinned in the engine unit
tests; here we assert ROUTE WIRING: mode dispatch, required-field validation, the
computable-system guard, and apply-flag persistence.

Fixtures: `client`, `db`.
"""

import pytest
from bson import ObjectId

from app.services.engine import mttf_dist
from tests.conftest import PREFIX

_WEAROUT_TIMES = [5200, 6100, 6800, 7300, 7700, 8100, 8700, 9200, 9500, 9900,
                  10400, 11200, 12000, 12800, 13500]


async def _analysis(client, project_id="proj-1"):
    r = await client.post(f"{PREFIX}/projects/{project_id}/analyses",
                          json={"project_id": project_id, "name": "host"})
    return r.json()["analysis"]["id"]


async def _component(client, aid, name="Motor Driver", fit=200):
    r = await client.post(f"{PREFIX}/analyses/{aid}/components",
                          json={"name": name, "lambda_fit": fit})
    return r.json()["component"]["id"]


async def _incomplete(client, aid, name="NoRate"):
    r = await client.post(f"{PREFIX}/analyses/{aid}/components", json={"name": name})
    return r.json()["component"]["id"]


def _wearout_records():
    return ([{"time": h, "censored": False} for h in _WEAROUT_TIMES]
            + [{"time": 14600, "censored": True} for _ in range(45)])


# ==========================================================================
# life-data save / get
# ==========================================================================
async def test_save_and_get_life_data(client):
    aid = await _analysis(client)
    cid = await _component(client, aid)
    recs = [{"time": 1000, "censored": False}, {"time": 2000, "censored": True}]
    r = await client.post(f"{PREFIX}/analyses/{aid}/life-data",
                          json={"component_id": cid, "records": recs})
    assert r.status_code == 200, r.text
    assert r.json()["count"] == 2

    g = await client.get(f"{PREFIX}/analyses/{aid}/life-data", params={"component_id": cid})
    assert g.status_code == 200
    assert len(g.json()["records"]) == 2


async def test_save_life_data_replaces_not_appends(client, db):
    aid = await _analysis(client)
    cid = await _component(client, aid)
    await client.post(f"{PREFIX}/analyses/{aid}/life-data",
                      json={"component_id": cid, "records": [{"time": 1, "censored": False}]})
    await client.post(f"{PREFIX}/analyses/{aid}/life-data",
                      json={"component_id": cid, "records": [{"time": 2, "censored": False},
                                                             {"time": 3, "censored": False}]})
    # replace_one upsert → one doc, holding the latest 2 records
    assert await db.reliability_life_data.count_documents(
        {"analysis_id": aid, "component_id": cid}) == 1
    g = await client.get(f"{PREFIX}/analyses/{aid}/life-data", params={"component_id": cid})
    assert len(g.json()["records"]) == 2


async def test_get_life_data_none_returns_empty(client):
    aid = await _analysis(client)
    cid = await _component(client, aid)
    g = await client.get(f"{PREFIX}/analyses/{aid}/life-data", params={"component_id": cid})
    assert g.json()["records"] == []


async def test_save_life_data_missing_analysis_404(client):
    r = await client.post(f"{PREFIX}/analyses/{ObjectId()}/life-data",
                          json={"component_id": str(ObjectId()), "records": []})
    assert r.status_code == 404


# ==========================================================================
# count-mode field-update
# ==========================================================================
async def test_count_mode_returns_verdict_not_applied(client, db):
    aid = await _analysis(client)
    cid = await _component(client, aid)
    r = await client.post(f"{PREFIX}/analyses/{aid}/field-update", json={
        "component_id": cid, "mode": "count",
        "failures": 5, "units": 100, "hours": 2000, "apply": False})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["applied"] is False
    assert "verdict" in body and "before" in body and "after" in body
    assert body["updated_dist"]["dist"]["kind"] == "exponential"
    # apply=False → component dist unchanged in DB
    doc = await db.reliability_components.find_one({"_id": ObjectId(cid)})
    assert doc["source"] == "manual"   # not field-fitted


async def test_count_mode_missing_fields_400(client):
    aid = await _analysis(client)
    cid = await _component(client, aid)
    # units + hours omitted
    r = await client.post(f"{PREFIX}/analyses/{aid}/field-update", json={
        "component_id": cid, "mode": "count", "failures": 5, "apply": False})
    assert r.status_code == 400
    assert "failures, units" in r.json()["detail"]


async def test_count_mode_apply_persists_dist(client, db):
    aid = await _analysis(client)
    cid = await _component(client, aid)
    r = await client.post(f"{PREFIX}/analyses/{aid}/field-update", json={
        "component_id": cid, "mode": "count",
        "failures": 5, "units": 100, "hours": 2000, "apply": True})
    assert r.status_code == 200, r.text
    assert r.json()["applied"] is True
    # DB now holds the re-fitted exponential dist, marked field-fitted + complete
    doc = await db.reliability_components.find_one({"_id": ObjectId(cid)})
    assert doc["source"] == "field-fitted"
    assert doc["incomplete"] is False
    assert doc["dist"]["kind"] == "exponential"
    # lambda_fit display recomputed as round((1/mttf)/1e-9, 3)
    expected = round((1.0 / mttf_dist(doc["dist"])) / 1e-9, 3)
    assert doc["lambda_fit"] == pytest.approx(expected, rel=1e-6)


# ==========================================================================
# life-mode field-update
# ==========================================================================
async def test_life_mode_refits_weibull_and_applies(client, db):
    aid = await _analysis(client)
    cid = await _component(client, aid)
    # store wear-out life data first
    await client.post(f"{PREFIX}/analyses/{aid}/life-data",
                      json={"component_id": cid, "records": _wearout_records()})
    r = await client.post(f"{PREFIX}/analyses/{aid}/field-update", json={
        "component_id": cid, "mode": "life", "apply": True})
    assert r.status_code == 200, r.text
    v = r.json()["verdict"]
    assert v["fitted_beta"] == pytest.approx(2.21, rel=0.1)
    assert v["wearout"] is True
    # persisted as a weibull dist
    doc = await db.reliability_components.find_one({"_id": ObjectId(cid)})
    assert doc["dist"]["kind"] == "weibull"
    assert doc["source"] == "field-fitted"


async def test_life_mode_no_data_400(client):
    aid = await _analysis(client)
    cid = await _component(client, aid)
    r = await client.post(f"{PREFIX}/analyses/{aid}/field-update", json={
        "component_id": cid, "mode": "life", "apply": False})
    assert r.status_code == 400
    assert "No life/field data" in r.json()["detail"]


async def test_life_mode_all_censored_400(client):
    aid = await _analysis(client)
    cid = await _component(client, aid)
    await client.post(f"{PREFIX}/analyses/{aid}/life-data",
                      json={"component_id": cid,
                            "records": [{"time": 1000, "censored": True},
                                        {"time": 2000, "censored": True}]})
    r = await client.post(f"{PREFIX}/analyses/{aid}/field-update", json={
        "component_id": cid, "mode": "life", "apply": False})
    assert r.status_code == 400
    assert "at least one failure" in r.json()["detail"]


# ==========================================================================
# computable-system guard
# ==========================================================================
async def test_field_update_unknown_component_400(client):
    aid = await _analysis(client)
    await _component(client, aid)   # a real component exists, but we target a bogus id
    r = await client.post(f"{PREFIX}/analyses/{aid}/field-update", json={
        "component_id": str(ObjectId()), "mode": "count",
        "failures": 1, "units": 10, "hours": 100})
    assert r.status_code == 400
    assert "not part of the current computable system" in r.json()["detail"]


async def test_field_update_incomplete_component_not_in_system_400(client):
    aid = await _analysis(client)
    # a dist-bearing component so the system is non-empty, plus an incomplete one
    await _component(client, aid, name="Good")
    bad = await _incomplete(client, aid, name="NoRate")
    r = await client.post(f"{PREFIX}/analyses/{aid}/field-update", json={
        "component_id": bad, "mode": "count",
        "failures": 1, "units": 10, "hours": 100})
    # incomplete component has no dist → not in system["components"] → 400
    assert r.status_code == 400
    assert "not part of the current computable system" in r.json()["detail"]


async def test_field_update_missing_analysis_404(client):
    r = await client.post(f"{PREFIX}/analyses/{ObjectId()}/field-update", json={
        "component_id": str(ObjectId()), "mode": "count",
        "failures": 1, "units": 10, "hours": 100})
    assert r.status_code == 404