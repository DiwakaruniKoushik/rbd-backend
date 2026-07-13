"""
Shared fixtures for the Reliability Backend test suite.

Seams:
  - identity  : verify_supabase_token is a real Depends -> app.dependency_overrides
  - database  : app.db.client is a module global -> point settings at a mongo:7.0
                testcontainer, recreate the motor client per test (loop-safe)
  - webhook   : _send_webhook is the single choke point -> async no-op, no HTTP
  - LLM       : architecture_extract._aclient (faked in that tier's own file)

Pure tiers (engine/bom/architecture) request none of these -> no Docker needed.
"""

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport
from testcontainers.mongodb import MongoDbContainer

from app.config import settings
from app.main import app, ensure_indexes
from app.auth import verify_supabase_token
from app.db import connect_to_mongo, close_mongo_connection, get_database


# --------------------------------------------------------------------------
# Mongo testcontainer — session-scoped, lazy (only starts when a test asks for
# `db`/`client`). Started synchronously; safe outside the event loop.
# --------------------------------------------------------------------------
@pytest.fixture(scope="session")
def mongo_container():
    with MongoDbContainer("mongo:7.0") as mc:
        yield mc


# --------------------------------------------------------------------------
# Per-test database. Recreate the motor client under THIS test's loop, drop the
# DB for a clean slate, ensure real indexes (unique constraints on rbd /
# life_data / results are load-bearing for the upsert paths).
# --------------------------------------------------------------------------
@pytest_asyncio.fixture
async def db(mongo_container):
    settings.MONGODB_URI = mongo_container.get_connection_url()
    settings.MONGODB_DATABASE = "reliability_test"

    await connect_to_mongo()            # sets the app.db.client global
    from app import db as db_module
    await db_module.client.drop_database(settings.MONGODB_DATABASE)
    await ensure_indexes()

    yield await get_database()

    await db_module.client.drop_database(settings.MONGODB_DATABASE)
    await close_mongo_connection()


# --------------------------------------------------------------------------
# Default authenticated user. Override per-test if a case needs a different one.
# --------------------------------------------------------------------------
def make_user(email: str = "tester@slikworks.dev", uid: str = "test-user-id") -> dict:
    return {"id": uid, "email": email}


async def _noop_send(*args, **kwargs):
    """Neutralize the fire-and-forget webhook: no HTTP, no collaboration backend."""
    return None


# --------------------------------------------------------------------------
# Route-tier client: ASGITransport over the app, auth bypassed, webhook silenced.
# (ASGITransport does not run lifespan — the `db` fixture owns connect/indexes.)
# --------------------------------------------------------------------------
@pytest_asyncio.fixture
async def client(db, monkeypatch):
    monkeypatch.setattr("app.utils.webhook_helper._send_webhook", _noop_send)
    app.dependency_overrides[verify_supabase_token] = lambda: make_user()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()


PREFIX = "/api/v1/reliability"