"""
Tests for app/utils/webhook_helper.py — the ONE place the real webhook path runs
(everywhere else the conftest replaces _send_webhook with a no-op).

No container. httpx.AsyncClient is faked at the module boundary:
  monkeypatch.setattr("app.utils.webhook_helper.httpx.AsyncClient", FakeClient)

_send_webhook branches:
  - COLLABORATION_BACKEND_URL unset -> early return, no client built
  - 200 -> POST to {url}/api/v1/webhooks/reliability-updated with the payload
  - non-200 -> warning, no raise
  - ConnectError / TimeoutException / generic Exception -> caught, no propagation

trigger_reliability_update_webhook is fire-and-forget: it schedules _send_webhook
as a background task and returns immediately. We test that scheduling, and the
no-running-loop RuntimeError branch.
"""

import asyncio
import httpx
import pytest

import app.utils.webhook_helper as WH
from app.config import settings


# --------------------------------------------------------------------------
# fake httpx.AsyncClient (async context manager)
# --------------------------------------------------------------------------
class _FakeResp:
    def __init__(self, status_code=200, text=""):
        self.status_code = status_code
        self.text = text


class _FakeClient:
    """Records .post calls; returns a canned response or raises a canned exception."""
    last_instance = None

    def __init__(self, resp=None, exc=None):
        self._resp = resp if resp is not None else _FakeResp(200)
        self._exc = exc
        self.calls = []
        _FakeClient.last_instance = self

    def __call__(self, *args, **kwargs):
        # allow the class itself to be used where AsyncClient(...) is called
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def post(self, url, json=None):
        self.calls.append((url, json))
        if self._exc:
            raise self._exc
        return self._resp


def _install(monkeypatch, resp=None, exc=None):
    inst = _FakeClient(resp=resp, exc=exc)
    # AsyncClient(timeout=...) is called, then used as `async with` → return our instance
    monkeypatch.setattr(WH.httpx, "AsyncClient", lambda *a, **k: inst)
    monkeypatch.setattr(settings, "COLLABORATION_BACKEND_URL", "http://collab.test")
    return inst


# ==========================================================================
# _send_webhook — direct
# ==========================================================================
@pytest.mark.asyncio
async def test_send_webhook_200_posts_expected_payload(monkeypatch):
    inst = _install(monkeypatch, resp=_FakeResp(200))
    await WH._send_webhook("proj-1", "user@x.com", "components", "an-123")
    assert len(inst.calls) == 1
    url, payload = inst.calls[0]
    assert url == "http://collab.test/api/v1/webhooks/reliability-updated"
    assert payload == {
        "projectId": "proj-1",
        "updatedBy": "user@x.com",
        "updateType": "components",
        "analysisId": "an-123",
    }


@pytest.mark.asyncio
async def test_send_webhook_non_200_no_raise(monkeypatch):
    inst = _install(monkeypatch, resp=_FakeResp(500, text="server error"))
    # should log a warning and return without raising
    await WH._send_webhook("p", "u", "rbd", None)
    assert len(inst.calls) == 1


@pytest.mark.asyncio
async def test_send_webhook_connect_error_swallowed(monkeypatch):
    _install(monkeypatch, exc=httpx.ConnectError("no route"))
    # must not propagate
    await WH._send_webhook("p", "u", "analysis", "a1")


@pytest.mark.asyncio
async def test_send_webhook_timeout_swallowed(monkeypatch):
    _install(monkeypatch, exc=httpx.TimeoutException("slow"))
    await WH._send_webhook("p", "u", "warranty", "a1")


@pytest.mark.asyncio
async def test_send_webhook_generic_exception_swallowed(monkeypatch):
    _install(monkeypatch, exc=ValueError("weird"))
    await WH._send_webhook("p", "u", "field_update", "a1")


@pytest.mark.asyncio
async def test_send_webhook_no_backend_url_early_return(monkeypatch):
    # URL unset → early return, AsyncClient never constructed
    monkeypatch.setattr(settings, "COLLABORATION_BACKEND_URL", "")
    built = {"count": 0}

    def _should_not_build(*a, **k):
        built["count"] += 1
        raise AssertionError("AsyncClient should not be constructed when URL is unset")

    monkeypatch.setattr(WH.httpx, "AsyncClient", _should_not_build)
    await WH._send_webhook("p", "u", "general", None)
    assert built["count"] == 0


# ==========================================================================
# trigger_reliability_update_webhook — fire-and-forget scheduling
# ==========================================================================
@pytest.mark.asyncio
async def test_trigger_schedules_background_task(monkeypatch):
    ran = {"payload": None}

    async def _spy(project_id, user_email, update_type, analysis_id):
        ran["payload"] = (project_id, user_email, update_type, analysis_id)

    monkeypatch.setattr(WH, "_send_webhook", _spy)
    # returns immediately (does not await the send)
    await WH.trigger_reliability_update_webhook("p", "u", "components", "a1")
    # give the scheduled task a tick to run
    await asyncio.sleep(0)
    assert ran["payload"] == ("p", "u", "components", "a1")


@pytest.mark.asyncio
async def test_trigger_swallows_create_task_runtimeerror(monkeypatch):
    # The `except RuntimeError` branch guards "no running event loop". That's
    # unreachable from a normally-awaited async def (a loop is always running by
    # then), so we exercise the branch directly: force create_task to raise and
    # assert trigger_* swallows it (returns without propagating).
    async def _spy(*a, **k):
        pass
    monkeypatch.setattr(WH, "_send_webhook", _spy)

    def _boom(*a, **k):
        raise RuntimeError("no running event loop")
    monkeypatch.setattr(WH.asyncio, "create_task", _boom)

    # must not raise
    await WH.trigger_reliability_update_webhook("p", "u", "general", None)