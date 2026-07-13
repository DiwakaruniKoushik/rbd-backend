"""
Route-tier tests for app/api/v1/components.py.

The logic worth pinning is _resolve_dist (decides `incomplete`, builds `dist`,
computes the display `lambda_fit`) and the PATCH merge, which reads the EXISTING
stored dist to fill params the request omits. Weibull display values are computed
from the engine's mttf_dist so assertions track the real formula, not magic numbers.

Fixtures: `client` (auth bypassed, webhook silenced), `db` (fresh Mongo).
"""

import pytest
from bson import ObjectId

from app.services.engine import mttf_dist, FIT
from tests.conftest import PREFIX


def _weibull_display_fit(beta, eta):
    """Mirror _resolve_dist's weibull branch: round((1/MTTF)/FIT, 3)."""
    return round((1.0 / mttf_dist({"kind": "weibull", "beta": beta, "eta": eta})) / FIT, 3)


async def _analysis(client, project_id="proj-1"):
    r = await client.post(f"{PREFIX}/projects/{project_id}/analyses",
                          json={"project_id": project_id, "name": "host"})
    return r.json()["analysis"]["id"]


async def _create_component(client, aid, **body):
    r = await client.post(f"{PREFIX}/analyses/{aid}/components", json=body)
    return r


# ==========================================================================
# create — exponential
# ==========================================================================
async def test_create_exponential_complete(client):
    aid = await _analysis(client)
    r = await _create_component(client, aid, name="PSU", lambda_fit=120)
    assert r.status_code == 201, r.text
    c = r.json()["component"]
    assert c["dist"]["kind"] == "exponential"
    assert c["dist"]["lambda"] == pytest.approx(120 * FIT, rel=1e-9)
    assert c["lambda_fit"] == 120
    assert c["incomplete"] is False
    assert c["source"] == "manual"
    assert c["mttf_hours"] == pytest.approx(1.0 / (120 * FIT), rel=1e-9)


async def test_create_exponential_missing_rate_is_incomplete(client):
    aid = await _analysis(client)
    r = await _create_component(client, aid, name="No rate")
    c = r.json()["component"]
    assert c["incomplete"] is True
    assert c["dist"] is None
    assert c["lambda_fit"] is None


async def test_create_exponential_zero_and_negative_incomplete(client):
    aid = await _analysis(client)
    for bad in (0, -5):
        r = await _create_component(client, aid, name=f"bad{bad}", lambda_fit=bad)
        assert r.json()["component"]["incomplete"] is True


# ==========================================================================
# create — weibull
# ==========================================================================
async def test_create_weibull_complete(client):
    aid = await _analysis(client)
    r = await _create_component(client, aid, name="Bearing",
                                dist_kind="weibull", beta=2.0, eta=10000.0)
    assert r.status_code == 201, r.text
    c = r.json()["component"]
    assert c["dist"] == {"kind": "weibull", "beta": 2.0, "eta": 10000.0}
    assert c["dist_kind"] == "weibull"
    assert c["beta"] == 2.0 and c["eta"] == 10000.0
    assert c["incomplete"] is False
    # display lambda_fit is the equivalent 1/MTTF in FIT
    assert c["lambda_fit"] == pytest.approx(_weibull_display_fit(2.0, 10000.0), rel=1e-6)
    assert c["mttf_hours"] == pytest.approx(mttf_dist(c["dist"]), rel=1e-9)


async def test_create_weibull_missing_param_incomplete(client):
    aid = await _analysis(client)
    # beta present, eta missing → incomplete
    r = await _create_component(client, aid, name="half", dist_kind="weibull", beta=2.0)
    c = r.json()["component"]
    assert c["incomplete"] is True and c["dist"] is None
    # eta present, beta zero → incomplete
    r2 = await _create_component(client, aid, name="half2", dist_kind="weibull", beta=0, eta=5000)
    assert r2.json()["component"]["incomplete"] is True


# ==========================================================================
# role ↔ redundant coupling
# ==========================================================================
async def test_create_role_parallel_sets_redundant(client):
    aid = await _analysis(client)
    r = await _create_component(client, aid, name="Sensor", lambda_fit=80, role="parallel")
    c = r.json()["component"]
    assert c["role"] == "parallel" and c["redundant"] is True


async def test_create_invalid_role_defaults_series(client):
    aid = await _analysis(client)
    r = await _create_component(client, aid, name="X", lambda_fit=80, role="banana")
    c = r.json()["component"]
    assert c["role"] == "series" and c["redundant"] is False


async def test_create_quantity_clamped_min_one(client):
    aid = await _analysis(client)
    r = await _create_component(client, aid, name="Q", lambda_fit=80, quantity=0)
    assert r.json()["component"]["quantity"] == 1


async def test_create_on_missing_analysis_404(client):
    r = await client.post(f"{PREFIX}/analyses/{ObjectId()}/components",
                          json={"name": "orphan", "lambda_fit": 10})
    assert r.status_code == 404


# ==========================================================================
# list
# ==========================================================================
async def test_list_components_created_order(client):
    aid = await _analysis(client)
    for nm in ("first", "second", "third"):
        await _create_component(client, aid, name=nm, lambda_fit=100)
    r = await client.get(f"{PREFIX}/analyses/{aid}/components")
    assert r.status_code == 200
    names = [c["name"] for c in r.json()["components"]]
    assert names == ["first", "second", "third"]   # sorted by created_at asc


async def test_list_empty(client):
    aid = await _analysis(client)
    r = await client.get(f"{PREFIX}/analyses/{aid}/components")
    assert r.json()["components"] == []


# ==========================================================================
# patch — the merge that reads the existing dist
# ==========================================================================
async def _make(client, aid, **body):
    return (await _create_component(client, aid, **body)).json()["component"]


async def test_patch_name_and_mttr(client):
    aid = await _analysis(client)
    c = await _make(client, aid, name="old", lambda_fit=100, mttr_hours=2)
    r = await client.patch(f"{PREFIX}/components/{c['id']}", json={"name": "new", "mttr_hours": 9})
    body = r.json()["component"]
    assert body["name"] == "new" and body["mttr_hours"] == 9.0
    # dist untouched
    assert body["dist"]["kind"] == "exponential"


async def test_patch_lambda_fit_on_exponential(client):
    aid = await _analysis(client)
    c = await _make(client, aid, name="e", lambda_fit=100)
    r = await client.patch(f"{PREFIX}/components/{c['id']}", json={"lambda_fit": 250})
    body = r.json()["component"]
    assert body["lambda_fit"] == 250
    assert body["dist"]["lambda"] == pytest.approx(250 * FIT, rel=1e-9)


async def test_patch_weibull_eta_only_reads_existing_beta(client):
    aid = await _analysis(client)
    c = await _make(client, aid, name="w", dist_kind="weibull", beta=2.0, eta=10000.0)
    # patch ONLY eta → the route must pull beta=2.0 from the stored dist
    r = await client.patch(f"{PREFIX}/components/{c['id']}", json={"eta": 20000.0})
    body = r.json()["component"]
    assert body["dist"] == {"kind": "weibull", "beta": 2.0, "eta": 20000.0}
    assert body["lambda_fit"] == pytest.approx(_weibull_display_fit(2.0, 20000.0), rel=1e-6)


async def test_patch_exp_to_weibull(client):
    aid = await _analysis(client)
    c = await _make(client, aid, name="conv", lambda_fit=100)
    r = await client.patch(f"{PREFIX}/components/{c['id']}",
                           json={"dist_kind": "weibull", "beta": 1.5, "eta": 8000.0})
    body = r.json()["component"]
    assert body["dist"]["kind"] == "weibull"
    assert body["dist"]["beta"] == 1.5 and body["dist"]["eta"] == 8000.0
    assert body["incomplete"] is False


async def test_patch_can_make_component_incomplete(client):
    aid = await _analysis(client)
    c = await _make(client, aid, name="w", dist_kind="weibull", beta=2.0, eta=10000.0)
    # switch kind to weibull but drop eta to 0 → resolve returns incomplete
    r = await client.patch(f"{PREFIX}/components/{c['id']}", json={"dist_kind": "weibull", "eta": 0})
    body = r.json()["component"]
    assert body["incomplete"] is True
    assert body["dist"] is None


async def test_patch_role_updates_redundant(client):
    aid = await _analysis(client)
    c = await _make(client, aid, name="r", lambda_fit=80, role="series")
    r = await client.patch(f"{PREFIX}/components/{c['id']}", json={"role": "parallel"})
    body = r.json()["component"]
    assert body["role"] == "parallel" and body["redundant"] is True


async def test_patch_quantity_clamped(client):
    aid = await _analysis(client)
    c = await _make(client, aid, name="q", lambda_fit=80)
    r = await client.patch(f"{PREFIX}/components/{c['id']}", json={"quantity": -3})
    assert r.json()["component"]["quantity"] == 1


async def test_patch_missing_component_404(client):
    r = await client.patch(f"{PREFIX}/components/{ObjectId()}", json={"name": "x"})
    assert r.status_code == 404


async def test_patch_invalid_oid_400(client):
    r = await client.patch(f"{PREFIX}/components/not-an-oid", json={"name": "x"})
    assert r.status_code == 400


# ==========================================================================
# delete
# ==========================================================================
async def test_delete_component(client, db):
    aid = await _analysis(client)
    c = await _make(client, aid, name="doomed", lambda_fit=80)
    r = await client.delete(f"{PREFIX}/components/{c['id']}")
    assert r.status_code == 200
    assert r.json()["component_id"] == c["id"]
    assert await db.reliability_components.find_one({"_id": ObjectId(c["id"])}) is None


async def test_delete_missing_component_404(client):
    r = await client.delete(f"{PREFIX}/components/{ObjectId()}")
    assert r.status_code == 404