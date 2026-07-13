"""
Closes the _oid `except Exception -> HTTPException(400)` branches on the routers
whose invalid-ObjectId path wasn't already hit (bom, groups, field_update,
architecture). analyses/components/rbd/solve already cover their _oid 400 in
their own files. Cheap 400 guards — kept covered rather than floored.
"""

import pytest
from tests.conftest import PREFIX


async def test_bom_extract_invalid_oid_400(client):
    # bom uses _oid on file_id inside extract; the analysis path param is validated
    # via _analysis_or_404 -> _oid. A malformed analysis id -> 400.
    r = await client.post(f"{PREFIX}/analyses/not-an-oid/bom/extract", json={
        "file_id": "x", "sheet": "S", "header_row_index": 0,
        "column_map": {"part_number": "P"}, "failure_rate_source": {"mode": "manual", "unit": "FIT"}})
    assert r.status_code == 400


async def test_bom_inspect_invalid_oid_400(client):
    # inspect requires multipart; a tiny fake file is enough to reach _analysis_or_404
    r = await client.post(f"{PREFIX}/analyses/not-an-oid/bom/inspect",
                          files={"file": ("b.xlsx", b"x", "application/octet-stream")})
    assert r.status_code == 400


async def test_groups_create_invalid_oid_400(client):
    r = await client.post(f"{PREFIX}/analyses/not-an-oid/groups", json={"name": "g"})
    assert r.status_code == 400


async def test_field_update_invalid_oid_400(client):
    r = await client.post(f"{PREFIX}/analyses/not-an-oid/field-update", json={
        "component_id": "c", "mode": "count", "failures": 1, "units": 1, "hours": 1})
    assert r.status_code == 400


async def test_architecture_commit_invalid_oid_400(client):
    r = await client.post(f"{PREFIX}/analyses/not-an-oid/architecture/commit",
                          json={"components": [{"name": "X", "lambda_fit": 10}]})
    assert r.status_code == 400