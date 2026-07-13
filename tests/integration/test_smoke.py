"""Harness smoke test: container up, auth bypassed, DB round-trips, webhook silenced."""

from tests.conftest import PREFIX

async def test_health_no_db(client):
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json()["service"] == "reliability-backend"
    
async def test_create_then_get_analysis(client):
    # create (fires the webhook -> _send_webhook is a no-op, so no real HTTP)
    r = await client.post(
        f"{PREFIX}/projects/proj-1/analyses",
        json={"project_id": "proj-1", "name": "Smoke DCU"},
    )
    assert r.status_code == 201, r.text
    a = r.json()["analysis"]
    assert a["project_id"] == "proj-1"
    assert a["name"] == "Smoke DCU"
    assert a["status"] == "draft"
    assert a["config"]["fleet"] == 4800  # DEFAULT_CONFIG applied

    # fetch it back by id
    r2 = await client.get(f"{PREFIX}/analyses/{a['id']}")
    assert r2.status_code == 200, r2.text
    assert r2.json()["analysis"]["id"] == a["id"]    