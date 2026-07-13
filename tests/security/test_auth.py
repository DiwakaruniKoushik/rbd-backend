"""
Security-tier tests for app/auth.py :: verify_supabase_token.

Header-parsing guards are pure (no network). The token-verification path calls
supabase.create_client, which auth.py imports INSIDE the function
(`from supabase import create_client`). So the seam is the source module:
  monkeypatch.setattr("supabase.create_client", fake)
The in-function import then binds to the fake.

Branches (all verified against source):
  - no header            -> 401 "Authorization header missing"
  - bad scheme           -> 401 "Invalid authentication scheme"
  - malformed header     -> 401 "Invalid authorization header format"
  - valid user           -> {"id", "email"}
  - response.user None   -> 401 "Invalid or expired token"
  - falsy response       -> 401 "Invalid or expired token"
  - get_user raises       -> 401 "Token verification failed: ..."
    (the `except HTTPException: raise` guard means the in-try 401 is NOT
     re-wrapped by the generic handler)

No container.
"""

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.auth import verify_supabase_token


def _fake_create_client(user=SimpleNamespace(id="uid-1", email="a@b.com"),
                        response_falsy=False, raises=None):
    """Build a create_client stub whose .auth.get_user(token) behaves as configured."""
    def _create(url, key):
        def get_user(token):
            if raises is not None:
                raise raises
            if response_falsy:
                return None
            return SimpleNamespace(user=user)
        return SimpleNamespace(auth=SimpleNamespace(get_user=get_user))
    return _create


# ==========================================================================
# header-parsing guards (pure)
# ==========================================================================
async def test_missing_header_401():
    with pytest.raises(HTTPException) as ei:
        await verify_supabase_token(authorization=None)
    assert ei.value.status_code == 401
    assert ei.value.detail == "Authorization header missing"


async def test_bad_scheme_401():
    with pytest.raises(HTTPException) as ei:
        await verify_supabase_token(authorization="Basic abc123")
    assert ei.value.status_code == 401
    assert "authentication scheme" in ei.value.detail.lower()


async def test_malformed_header_401():
    # single token, no space → split() yields 1 elt → ValueError on unpack
    with pytest.raises(HTTPException) as ei:
        await verify_supabase_token(authorization="tokenwithnoscheme")
    assert ei.value.status_code == 401
    assert "authorization header format" in ei.value.detail.lower()


async def test_too_many_parts_is_malformed_401():
    # "Bearer a b" → split() yields 3 → ValueError on 2-tuple unpack
    with pytest.raises(HTTPException) as ei:
        await verify_supabase_token(authorization="Bearer a b")
    assert ei.value.status_code == 401


# ==========================================================================
# supabase choke point
# ==========================================================================
async def test_valid_token_returns_identity(monkeypatch):
    monkeypatch.setattr("supabase.create_client",
                        _fake_create_client(user=SimpleNamespace(id="uid-9", email="x@y.z")))
    out = await verify_supabase_token(authorization="Bearer goodtoken")
    assert out == {"id": "uid-9", "email": "x@y.z"}


async def test_user_none_is_401(monkeypatch):
    monkeypatch.setattr("supabase.create_client",
                        _fake_create_client(user=None))
    with pytest.raises(HTTPException) as ei:
        await verify_supabase_token(authorization="Bearer sometoken")
    assert ei.value.status_code == 401
    assert ei.value.detail == "Invalid or expired token"


async def test_falsy_response_is_401(monkeypatch):
    monkeypatch.setattr("supabase.create_client",
                        _fake_create_client(response_falsy=True))
    with pytest.raises(HTTPException) as ei:
        await verify_supabase_token(authorization="Bearer sometoken")
    assert ei.value.status_code == 401
    assert ei.value.detail == "Invalid or expired token"


async def test_get_user_exception_wrapped_as_401(monkeypatch):
    monkeypatch.setattr("supabase.create_client",
                        _fake_create_client(raises=ValueError("network dead")))
    with pytest.raises(HTTPException) as ei:
        await verify_supabase_token(authorization="Bearer sometoken")
    assert ei.value.status_code == 401
    assert "Token verification failed" in ei.value.detail
    assert "network dead" in ei.value.detail


async def test_inner_401_not_rewrapped(monkeypatch):
    # The `except HTTPException: raise` guard: the "Invalid or expired token" 401
    # raised inside the try must NOT be swallowed/rewrapped by the generic handler.
    monkeypatch.setattr("supabase.create_client",
                        _fake_create_client(user=None))
    with pytest.raises(HTTPException) as ei:
        await verify_supabase_token(authorization="Bearer x")
    # detail is the clean invalid-token message, NOT "Token verification failed: ..."
    assert ei.value.detail == "Invalid or expired token"
    assert "Token verification failed" not in ei.value.detail