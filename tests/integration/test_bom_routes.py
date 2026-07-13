"""
Route-tier tests for app/api/v1/bom.py — the two-step inspect -> extract flow.

The headline is the route-level FAIL-CLOSED enforcement: when bom_parser returns
ANY error, extract raises 422 and persists NOTHING (the route counterpart to the
parser unit test test_partial_sheet_returns_both_components_and_errors).

Also: multipart upload guards, fingerprint-based suggested_mapping, versioned
immutable mappings, and redundancy-group building from a BOM `group` column.

Fixtures: `client`, `db`. Multipart uploads via httpx `files=`; the route's
form field is `file` (UploadFile = File(...)).
"""

import io
import pytest
from bson import ObjectId
from openpyxl import Workbook

from tests.conftest import PREFIX


def _wb_bytes(rows, sheet="BOM") -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = sheet
    for r in rows:
        ws.append(r)
    bio = io.BytesIO()
    wb.save(bio)
    return bio.getvalue()


_GOOD_ROWS = [
    ["Part Number", "Description", "Qty", "FIT", "Group", "Beta"],
    ["PSU-1", "Power Supply", 1, 120, "", ""],
    ["SEN-A", "Sensor A", 1, 80, "Sensors", 0.05],
    ["SEN-B", "Sensor B", 1, 80, "Sensors", ""],
]
_GOOD_MAP = {
    "part_number": "Part Number", "description": "Description",
    "quantity": "Qty", "group": "Group", "beta": "Beta",
}
_GOOD_RATE = {"mode": "bom_column", "unit": "FIT", "column": "FIT"}


async def _analysis(client, project_id="proj-1"):
    r = await client.post(f"{PREFIX}/projects/{project_id}/analyses",
                          json={"project_id": project_id, "name": "host"})
    return r.json()["analysis"]["id"]


def _upload(data: bytes, filename="bom.xlsx"):
    return {"file": (filename, data,
                     "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}


async def _inspect(client, aid, data, filename="bom.xlsx"):
    return await client.post(f"{PREFIX}/analyses/{aid}/bom/inspect", files=_upload(data, filename))


# ==========================================================================
# inspect
# ==========================================================================
async def test_inspect_valid_xlsx(client, db):
    aid = await _analysis(client)
    r = await _inspect(client, aid, _wb_bytes(_GOOD_ROWS))
    assert r.status_code == 200, r.text
    body = r.json()
    assert "file_id" in body and "sha256" in body
    assert body["sheets"][0]["headers"][0] == "Part Number"
    assert body["suggested_mapping"] is None   # no prior mapping yet
    # file bytes persisted
    f = await db.reliability_bom_files.find_one({"_id": ObjectId(body["file_id"])})
    assert f is not None and f["analysis_id"] == aid


async def test_inspect_rejects_non_xlsx(client):
    aid = await _analysis(client)
    r = await client.post(f"{PREFIX}/analyses/{aid}/bom/inspect",
                          files={"file": ("data.csv", b"a,b,c", "text/csv")})
    assert r.status_code == 400
    assert "xlsx" in r.json()["detail"].lower()


async def test_inspect_empty_file(client):
    aid = await _analysis(client)
    r = await _inspect(client, aid, b"", filename="empty.xlsx")
    # empty bytes: <=0 length -> 400 "Empty file" (or workbook-read 400)
    assert r.status_code == 400


async def test_inspect_oversized_413(client, monkeypatch):
    aid = await _analysis(client)
    # force a tiny cap so a normal workbook trips the 413 without a 10MB upload
    from app.config import settings
    monkeypatch.setattr(settings, "MAX_BOM_BYTES", 10)
    r = await _inspect(client, aid, _wb_bytes(_GOOD_ROWS))
    assert r.status_code == 413


async def test_inspect_unreadable_workbook_400(client):
    aid = await _analysis(client)
    # .xlsx extension but not a real workbook -> load_workbook raises -> 400
    r = await _inspect(client, aid, b"this is not a zip/xlsx at all")
    assert r.status_code == 400
    assert "Could not read workbook" in r.json()["detail"]


async def test_inspect_missing_analysis_404(client):
    r = await client.post(f"{PREFIX}/analyses/{ObjectId()}/bom/inspect",
                          files=_upload(_wb_bytes(_GOOD_ROWS)))
    assert r.status_code == 404


# ==========================================================================
# extract — happy path + versioning + group build
# ==========================================================================
async def _inspect_then_ids(client, aid, data):
    r = await _inspect(client, aid, data)
    body = r.json()
    return body["file_id"]


async def test_extract_happy_creates_components_and_group(client, db):
    aid = await _analysis(client)
    file_id = await _inspect_then_ids(client, aid, _wb_bytes(_GOOD_ROWS))
    r = await client.post(f"{PREFIX}/analyses/{aid}/bom/extract", json={
        "file_id": file_id, "sheet": "BOM", "header_row_index": 0,
        "column_map": _GOOD_MAP, "failure_rate_source": _GOOD_RATE,
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["created"] == 3
    assert body["incomplete"] == 0
    assert body["mapping_version"] == 1
    # 3 components persisted
    assert await db.reliability_components.count_documents({"analysis_id": aid}) == 3
    # the two 'Sensors' parts -> one parallel group
    assert body["groups_created"] == 1
    groups = [g async for g in db.reliability_groups.find({"analysis_id": aid})]
    assert len(groups) == 1 and groups[0]["name"] == "Sensors"
    assert groups[0]["beta"] == 0.05   # from the first member's beta column
    # mapping doc persisted
    m = await db.reliability_bom_mappings.find_one({"_id": ObjectId(body["mapping_id"])})
    assert m is not None and m["version"] == 1


async def test_extract_mapping_version_increments(client, db):
    aid = await _analysis(client)
    data = _wb_bytes(_GOOD_ROWS)
    fid1 = await _inspect_then_ids(client, aid, data)
    r1 = await client.post(f"{PREFIX}/analyses/{aid}/bom/extract", json={
        "file_id": fid1, "sheet": "BOM", "header_row_index": 0,
        "column_map": _GOOD_MAP, "failure_rate_source": _GOOD_RATE})
    assert r1.json()["mapping_version"] == 1
    # same header fingerprint again -> version 2
    fid2 = await _inspect_then_ids(client, aid, data)
    r2 = await client.post(f"{PREFIX}/analyses/{aid}/bom/extract", json={
        "file_id": fid2, "sheet": "BOM", "header_row_index": 0,
        "column_map": _GOOD_MAP, "failure_rate_source": _GOOD_RATE})
    assert r2.json()["mapping_version"] == 2


# --------------------------------------------------------------------------
# BUG (documented, deferred): the suggested-mapping fingerprint contract is
# inconsistent between the two sides.
#   inspect_workbook computes header_fingerprint over ALL header cells in the row.
#   extract stores  header_fingerprint(list(column_map.values())) — MAPPED columns only.
# Whenever the sheet has ANY unmapped column (e.g. the rate column, which lives in
# failure_rate_source.column and is NOT in column_map), the two fingerprints differ,
# the $in lookup misses, and suggested_mapping is never returned. So the feature is
# effectively dead for realistic BOMs. Fix = make both sides hash the same header set.
#
# xfail(strict) below is the executable spec for the INTENDED behavior; it flips to a
# failure the moment the contract is fixed, prompting removal of the xfail. The
# companion test pins the CURRENT (buggy) behavior so the branch stays covered.
# --------------------------------------------------------------------------
@pytest.mark.xfail(strict=True, reason="BUG: inspect hashes all headers, extract hashes "
                                       "only mapped columns -> fingerprints never match "
                                       "when a column is unmapped (e.g. the rate column)")
async def test_inspect_suggests_prior_mapping_intended(client):
    aid = await _analysis(client)
    data = _wb_bytes(_GOOD_ROWS)
    fid = await _inspect_then_ids(client, aid, data)
    await client.post(f"{PREFIX}/analyses/{aid}/bom/extract", json={
        "file_id": fid, "sheet": "BOM", "header_row_index": 0,
        "column_map": _GOOD_MAP, "failure_rate_source": _GOOD_RATE})
    # re-inspecting a file with the SAME headers SHOULD surface the prior mapping
    r = await _inspect(client, aid, data)
    sm = r.json()["suggested_mapping"]
    assert sm is not None                    # <-- fails today (bug); would pass once fixed
    assert sm["column_map"] == _GOOD_MAP


async def test_inspect_suggestion_misses_when_column_unmapped_current_behavior(client):
    # Pins the CURRENT behavior: because FIT is unmapped (it's in failure_rate_source,
    # not column_map), inspect's all-headers fingerprint != extract's mapped-only
    # fingerprint, so no suggestion is returned.
    aid = await _analysis(client)
    data = _wb_bytes(_GOOD_ROWS)
    fid = await _inspect_then_ids(client, aid, data)
    await client.post(f"{PREFIX}/analyses/{aid}/bom/extract", json={
        "file_id": fid, "sheet": "BOM", "header_row_index": 0,
        "column_map": _GOOD_MAP, "failure_rate_source": _GOOD_RATE})
    r = await _inspect(client, aid, data)
    assert r.json()["suggested_mapping"] is None


# ==========================================================================
# extract — FAIL-CLOSED (route rejects the ENTIRE import on any parser error)
# ==========================================================================
async def test_extract_fail_closed_persists_nothing(client, db):
    aid = await _analysis(client)
    rows = [["Part Number", "FIT"], ["GOOD-1", 100], ["BAD-1", "xyz"], ["GOOD-2", 200]]
    fid = await _inspect_then_ids(client, aid, _wb_bytes(rows))
    r = await client.post(f"{PREFIX}/analyses/{aid}/bom/extract", json={
        "file_id": fid, "sheet": "BOM", "header_row_index": 0,
        "column_map": {"part_number": "Part Number"},
        "failure_rate_source": {"mode": "bom_column", "unit": "FIT", "column": "FIT"}})
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail["message"] == "BOM extraction failed"
    assert len(detail["errors"]) >= 1
    # NOTHING persisted — the good rows are discarded too
    assert await db.reliability_components.count_documents({"analysis_id": aid}) == 0
    assert await db.reliability_bom_mappings.count_documents({"analysis_id": aid}) == 0


async def test_extract_no_components_422(client, db):
    aid = await _analysis(client)
    rows = [["Part Number", "FIT"]]   # header only, no data
    fid = await _inspect_then_ids(client, aid, _wb_bytes(rows))
    r = await client.post(f"{PREFIX}/analyses/{aid}/bom/extract", json={
        "file_id": fid, "sheet": "BOM", "header_row_index": 0,
        "column_map": {"part_number": "Part Number"},
        "failure_rate_source": {"mode": "bom_column", "unit": "FIT", "column": "FIT"}})
    assert r.status_code == 422
    assert r.json()["detail"]["message"] == "No components extracted"


async def test_extract_unknown_file_id_404(client):
    aid = await _analysis(client)
    r = await client.post(f"{PREFIX}/analyses/{aid}/bom/extract", json={
        "file_id": str(ObjectId()), "sheet": "BOM", "header_row_index": 0,
        "column_map": {"part_number": "Part Number"},
        "failure_rate_source": _GOOD_RATE})
    assert r.status_code == 404


async def test_extract_missing_analysis_404(client):
    r = await client.post(f"{PREFIX}/analyses/{ObjectId()}/bom/extract", json={
        "file_id": str(ObjectId()), "sheet": "BOM", "header_row_index": 0,
        "column_map": {"part_number": "Part Number"}, "failure_rate_source": _GOOD_RATE})
    assert r.status_code == 404