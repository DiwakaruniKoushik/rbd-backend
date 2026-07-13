"""
Route-tier tests for app/api/v1/solve.py — the integration capstone tying the
engine to the DB: build_system_for_analysis (loader) -> solve_bundle (engine) ->
snapshot persist -> deterministic hash.

Covered:
  - empty-system early return (no components, and components-but-all-incomplete)
  - full bundle shape + route-added config/meta/hash
  - what-if query overrides (fleet/years/hours_per_day/cost) flow into cfg,
    recompute warranty_hours, and change the hash
  - hash stability (identical calls) vs sensitivity (cfg change)
  - snapshot upsert (one reliability_results doc per analysis)
  - 404 / 400 guards

Fixtures: `client`, `db`.
"""

import pytest
from bson import ObjectId

from tests.conftest import PREFIX


async def _analysis(client, project_id="proj-1"):
    r = await client.post(f"{PREFIX}/projects/{project_id}/analyses",
                          json={"project_id": project_id, "name": "host"})
    return r.json()["analysis"]["id"]


async def _component(client, aid, name, fit=100):
    r = await client.post(f"{PREFIX}/analyses/{aid}/components",
                          json={"name": name, "lambda_fit": fit})
    return r.json()["component"]["id"]


async def _incomplete(client, aid, name):
    r = await client.post(f"{PREFIX}/analyses/{aid}/components", json={"name": name})
    return r.json()["component"]["id"]


BUNDLE_KEYS = [
    "mttf_hours", "mttf_years", "availability", "system_lambda_fit",
    "reliability_curve", "reliability_expression", "reliability_milestones",
    "critical_parts", "warranty",
]


# ==========================================================================
# empty-system guard
# ==========================================================================
async def test_solve_empty_no_components(client):
    aid = await _analysis(client)
    r = await client.get(f"{PREFIX}/analyses/{aid}/solve")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["empty"] is True
    assert "meta" in body and "config" in body
    assert "message" in body


async def test_solve_empty_when_all_incomplete(client):
    aid = await _analysis(client)
    await _incomplete(client, aid, "NoRate1")
    await _incomplete(client, aid, "NoRate2")
    r = await client.get(f"{PREFIX}/analyses/{aid}/solve")
    body = r.json()
    assert body["empty"] is True
    # meta reflects components present but none usable
    assert body["meta"]["total"] == 2
    assert body["meta"]["usable"] == 0
    assert body["meta"]["incomplete"] == 2


# ==========================================================================
# full solve
# ==========================================================================
async def test_solve_full_bundle_shape(client):
    aid = await _analysis(client)
    await _component(client, aid, "A", 120)
    await _component(client, aid, "B", 200)
    r = await client.get(f"{PREFIX}/analyses/{aid}/solve")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["empty"] is False
    for k in BUNDLE_KEYS:
        assert k in body, f"missing bundle key {k}"
    # route-added fields
    assert "hash" in body
    assert "meta" in body
    assert body["config"]["warranty_hours"] == pytest.approx(2.0 * 365 * 20.0)  # defaults
    assert body["meta"]["usable"] == 2


async def test_solve_milestones_match_config(client):
    aid = await _analysis(client)
    await _component(client, aid, "A", 500)
    r = await client.get(f"{PREFIX}/analyses/{aid}/solve")
    body = r.json()
    ms = body["reliability_milestones"]
    # milestone keys present and in [0,1]
    for key in ("one_year", "warranty", "mttf", "two_mttf"):
        assert 0.0 <= ms[key] <= 1.0
    # R is monotone: one_year >= warranty (14600h > 8760h) for these defaults
    assert ms["one_year"] >= ms["warranty"]


# ==========================================================================
# what-if query overrides
# ==========================================================================
async def test_solve_fleet_override_flows_to_warranty(client):
    aid = await _analysis(client)
    await _component(client, aid, "A", 500)
    r = await client.get(f"{PREFIX}/analyses/{aid}/solve", params={"fleet": 10000})
    body = r.json()
    assert body["config"]["fleet"] == 10000
    assert body["warranty"]["fleet"] == 10000


async def test_solve_years_and_hours_recompute_warranty_hours(client):
    aid = await _analysis(client)
    await _component(client, aid, "A", 500)
    r = await client.get(f"{PREFIX}/analyses/{aid}/solve",
                         params={"years": 1, "hours_per_day": 24})
    body = r.json()
    # warranty_hours = years * 365 * hours_per_day = 1 * 365 * 24 = 8760
    assert body["config"]["warranty_hours"] == pytest.approx(8760.0)
    assert body["warranty"]["warranty_hours"] == pytest.approx(8760.0)


async def test_solve_cost_override(client):
    aid = await _analysis(client)
    await _component(client, aid, "A", 500)
    r = await client.get(f"{PREFIX}/analyses/{aid}/solve", params={"cost": 5000})
    body = r.json()
    assert body["config"]["cost_per_claim"] == 5000
    # expected_cost = expected_returns * cost_per_claim
    w = body["warranty"]
    assert w["expected_cost"] == pytest.approx(w["expected_returns"] * 5000, rel=1e-6)


# ==========================================================================
# hash stability + sensitivity
# ==========================================================================
async def test_solve_hash_stable_across_identical_calls(client):
    aid = await _analysis(client)
    await _component(client, aid, "A", 120)
    await _component(client, aid, "B", 200)
    h1 = (await client.get(f"{PREFIX}/analyses/{aid}/solve")).json()["hash"]
    h2 = (await client.get(f"{PREFIX}/analyses/{aid}/solve")).json()["hash"]
    assert h1 == h2


async def test_solve_hash_changes_with_config_override(client):
    aid = await _analysis(client)
    await _component(client, aid, "A", 120)
    base = (await client.get(f"{PREFIX}/analyses/{aid}/solve")).json()["hash"]
    changed = (await client.get(f"{PREFIX}/analyses/{aid}/solve",
                                params={"fleet": 99999})).json()["hash"]
    assert base != changed


# ==========================================================================
# snapshot persistence (upsert)
# ==========================================================================
async def test_solve_persists_single_snapshot(client, db):
    aid = await _analysis(client)
    await _component(client, aid, "A", 120)
    await client.get(f"{PREFIX}/analyses/{aid}/solve")
    await client.get(f"{PREFIX}/analyses/{aid}/solve", params={"fleet": 500})
    # unique index on analysis_id → one snapshot, holding the latest
    assert await db.reliability_results.count_documents({"analysis_id": aid}) == 1
    snap = await db.reliability_results.find_one({"analysis_id": aid})
    assert snap["config"]["fleet"] == 500
    assert "hash" in snap and "mttf_hours" in snap


async def test_solve_empty_does_not_persist_snapshot(client, db):
    aid = await _analysis(client)
    await client.get(f"{PREFIX}/analyses/{aid}/solve")   # empty → early return before persist
    assert await db.reliability_results.count_documents({"analysis_id": aid}) == 0


# ==========================================================================
# guards
# ==========================================================================
async def test_solve_missing_analysis_404(client):
    r = await client.get(f"{PREFIX}/analyses/{ObjectId()}/solve")
    assert r.status_code == 404


async def test_solve_invalid_oid_400(client):
    r = await client.get(f"{PREFIX}/analyses/not-an-oid/solve")
    assert r.status_code == 400