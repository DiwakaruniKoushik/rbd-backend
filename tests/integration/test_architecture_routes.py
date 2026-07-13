"""
Route-tier tests for app/api/v1/architecture.py — the reliability module's only
AI surface (vision extract), plus the deterministic commit.

extract guard ladder (checked in this order by the route):
  1. ANTHROPIC_API_KEY unset      -> 503
  2. bad/absent image content-type-> 400
  3. size > MAX_BOM_BYTES         -> 413
  4. empty file                   -> 400
then extract_architecture (faked at the _aclient choke point):
  - happy                         -> derive_structure payload + message
  - RuntimeError                  -> 502
  - zero derived components       -> 422

commit (deterministic, no AI): creates components in series `position` order,
counts incomplete, 422 on empty list.

Choke-point seam (same as the unit test): patch the service module global
app.services.architecture_extract._aclient. The key-guard reads
settings.ANTHROPIC_API_KEY, so happy/502/422 paths set BOTH.

Fixtures: `client`, `db`.
"""

from types import SimpleNamespace

import pytest
from bson import ObjectId

import app.services.architecture_extract as AE
from app.config import settings
from tests.conftest import PREFIX

_PNG = ("diagram.png", b"\x89PNG\r\n\x1a\n" + b"0" * 32, "image/png")


async def _analysis(client, project_id="proj-1"):
    r = await client.post(f"{PREFIX}/projects/{project_id}/analyses",
                          json={"project_id": project_id, "name": "host"})
    return r.json()["analysis"]["id"]


def _tool_block(payload):
    return SimpleNamespace(type="tool_use", name="emit_architecture", input=payload)


def _fake_client(content):
    async def _create(**kwargs):
        return SimpleNamespace(content=content)
    return SimpleNamespace(messages=SimpleNamespace(create=_create))


def _enable_ai(monkeypatch, content):
    """Pass the key-guard AND fake the SDK so no real network call happens."""
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(AE, "_aclient", _fake_client(content))


# ==========================================================================
# extract — guard ladder
# ==========================================================================
async def test_extract_no_ai_key_503(client, monkeypatch):
    aid = await _analysis(client)
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "")   # first guard
    r = await client.post(f"{PREFIX}/analyses/{aid}/architecture/extract",
                          files={"file": _PNG})
    assert r.status_code == 503
    assert "not configured" in r.json()["detail"]


async def test_extract_bad_content_type_400(client, monkeypatch):
    aid = await _analysis(client)
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "test-key")
    r = await client.post(f"{PREFIX}/analyses/{aid}/architecture/extract",
                          files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    assert "PNG" in r.json()["detail"] or "image" in r.json()["detail"].lower()


async def test_extract_oversize_413(client, monkeypatch):
    aid = await _analysis(client)
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(settings, "MAX_BOM_BYTES", 4)   # tiny cap
    r = await client.post(f"{PREFIX}/analyses/{aid}/architecture/extract",
                          files={"file": _PNG})
    assert r.status_code == 413


async def test_extract_empty_file_400(client, monkeypatch):
    aid = await _analysis(client)
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "test-key")
    r = await client.post(f"{PREFIX}/analyses/{aid}/architecture/extract",
                          files={"file": ("empty.png", b"", "image/png")})
    assert r.status_code == 400


async def test_extract_missing_analysis_404(client, monkeypatch):
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "test-key")
    r = await client.post(f"{PREFIX}/analyses/{ObjectId()}/architecture/extract",
                          files={"file": _PNG})
    assert r.status_code == 404


# ==========================================================================
# extract — through the AI choke point
# ==========================================================================
async def test_extract_happy_returns_structure(client, monkeypatch):
    aid = await _analysis(client)
    payload = {"components": [
        {"name": "PSU", "type": "power", "connects_to": ["Ctrl"]},
        {"name": "Ctrl", "type": "mcu", "connects_to": []},
    ]}
    _enable_ai(monkeypatch, [_tool_block(payload)])
    r = await client.post(f"{PREFIX}/analyses/{aid}/architecture/extract",
                          files={"file": _PNG})
    assert r.status_code == 200, r.text
    body = r.json()
    assert {c["name"] for c in body["components"]} == {"PSU", "Ctrl"}
    assert body["edges"] == [{"from": "PSU", "to": "Ctrl"}]
    assert body["order"] == ["PSU", "Ctrl"]
    assert "redundancy_hints" in body
    assert "message" in body
    # nothing persisted — extract is a reviewable draft only
    # (no components collection write in this route)


async def test_extract_runtimeerror_maps_to_502(client, monkeypatch):
    aid = await _analysis(client)
    # model returns only text, no tool_use → extract_architecture raises RuntimeError
    _enable_ai(monkeypatch, [SimpleNamespace(type="text", text="can't read")])
    r = await client.post(f"{PREFIX}/analyses/{aid}/architecture/extract",
                          files={"file": _PNG})
    assert r.status_code == 502


async def test_extract_zero_components_422(client, monkeypatch):
    aid = await _analysis(client)
    # AI returns only blank-named components → derive_structure yields [] → 422
    payload = {"components": [{"name": "", "type": "x", "connects_to": []},
                              {"name": "   ", "type": "y", "connects_to": []}]}
    _enable_ai(monkeypatch, [_tool_block(payload)])
    r = await client.post(f"{PREFIX}/analyses/{aid}/architecture/extract",
                          files={"file": _PNG})
    assert r.status_code == 422
    assert "No components" in r.json()["detail"]


# ==========================================================================
# commit — deterministic, no AI
# ==========================================================================
async def test_commit_creates_components_in_order(client, db):
    aid = await _analysis(client)
    r = await client.post(f"{PREFIX}/analyses/{aid}/architecture/commit", json={
        "components": [
            {"name": "PSU", "type": "power", "lambda_fit": 120},
            {"name": "Ctrl", "type": "mcu", "lambda_fit": 80},
            {"name": "Drv", "type": "driver"},   # no rate → incomplete
        ]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["created"] == 3
    assert body["incomplete"] == 1   # Drv has no rate

    docs = [c async for c in db.reliability_components.find({"analysis_id": aid}).sort("position", 1)]
    assert [d["name"] for d in docs] == ["PSU", "Ctrl", "Drv"]
    # dist built for the two rated parts, None for the incomplete one
    assert docs[0]["dist"]["kind"] == "exponential"
    assert docs[2]["dist"] is None
    assert docs[2]["incomplete"] is True
    assert docs[0]["source"] == "architecture"


async def test_commit_empty_list_422(client):
    aid = await _analysis(client)
    r = await client.post(f"{PREFIX}/analyses/{aid}/architecture/commit",
                          json={"components": []})
    assert r.status_code == 422


async def test_commit_missing_analysis_404(client):
    r = await client.post(f"{PREFIX}/analyses/{ObjectId()}/architecture/commit",
                          json={"components": [{"name": "X", "lambda_fit": 10}]})
    assert r.status_code == 404


async def test_commit_quantity_clamped(client, db):
    aid = await _analysis(client)
    r = await client.post(f"{PREFIX}/analyses/{aid}/architecture/commit", json={
        "components": [{"name": "X", "lambda_fit": 10, "quantity": 0}]})
    assert r.status_code == 200
    doc = await db.reliability_components.find_one({"analysis_id": aid})
    assert doc["quantity"] == 1   # max(1, quantity)