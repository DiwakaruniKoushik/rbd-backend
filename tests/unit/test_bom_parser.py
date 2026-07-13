"""
Pure tests for the deterministic BOM parser (app/services/bom_parser.py).

No DB, no network — builds tiny in-memory .xlsx workbooks with openpyxl and
drives inspect_workbook / extract_components directly. openpyxl 3.1.5 (matches
the app pin), read_only + data_only path exercised exactly as the route uses it.

The parser is FAIL-CLOSED: the bom.py route rejects the ENTIRE import if
extract_components returns any errors. So the error matrix is the core value —
each case asserts (a) no components leak through and/or (b) the specific error is
reported with the human 1-based Excel row.

Behavior is treated as intended (per decision): surprising-but-deliberate quirks
are pinned with an explanatory comment, not flagged as bugs.
"""

import io
import pytest
from openpyxl import Workbook

from app.services import bom_parser as B
from app.services.engine import FIT


# --------------------------------------------------------------------------
# helpers: build an in-memory workbook from rows
# --------------------------------------------------------------------------
def _wb_bytes(sheets: dict) -> bytes:
    """sheets: {sheet_name: [ [row cells...], ... ]}. First key is the active sheet."""
    wb = Workbook()
    first = True
    for name, rows in sheets.items():
        ws = wb.active if first else wb.create_sheet()
        if first:
            ws.title = name
            first = False
        else:
            ws.title = name
        for r in rows:
            ws.append(r)
    bio = io.BytesIO()
    wb.save(bio)
    return bio.getvalue()


# a clean, fully-valid BOM: headers on row 0, three parts, a FIT rate column
_GOOD_ROWS = [
    ["Part Number", "Description", "Qty", "FIT", "Group", "Beta"],
    ["PSU-1", "Power Supply", 1, 120, "", ""],
    ["SEN-A", "Sensor A", 2, 80, "Sensors", 0.05],
    ["SEN-B", "Sensor B", 1, 80, "Sensors", ""],
]

_GOOD_MAP = {
    "part_number": "Part Number",
    "description": "Description",
    "quantity": "Qty",
    "group": "Group",
    "beta": "Beta",
}
_GOOD_RATE = {"mode": "bom_column", "unit": "FIT", "column": "FIT"}


def _good_bytes():
    return _wb_bytes({"BOM": _GOOD_ROWS})


# ==========================================================================
# sha256_bytes / header_fingerprint / _detect_header_row / _to_fit  (pure)
# ==========================================================================
def test_sha256_bytes_stable():
    assert B.sha256_bytes(b"abc") == B.sha256_bytes(b"abc")
    assert B.sha256_bytes(b"abc") != B.sha256_bytes(b"abd")


def test_header_fingerprint_order_independent():
    a = B.header_fingerprint(["Part Number", "Qty", "FIT"])
    b = B.header_fingerprint(["FIT", "Part Number", "Qty"])
    assert a == b


def test_header_fingerprint_case_and_whitespace_independent():
    a = B.header_fingerprint(["Part Number", "FIT"])
    b = B.header_fingerprint(["  part number ", "fit"])
    assert a == b


def test_header_fingerprint_ignores_blank_headers():
    a = B.header_fingerprint(["Part Number", "FIT"])
    b = B.header_fingerprint(["Part Number", "", None, "FIT", "  "])
    assert a == b


def test_detect_header_row_first_with_two_nonempty():
    rows = [["title", None], [None, None], ["Part", "FIT", "Qty"], ["x", "1", "2"]]
    assert B._detect_header_row(rows) == 2


def test_detect_header_row_falls_back_to_zero():
    rows = [["only-one"], [None], ["   "]]  # never 2 non-empty
    assert B._detect_header_row(rows) == 0


def test_to_fit_units():
    assert B._to_fit(120, "FIT") == 120
    # MTBF_h: 1/MTBF converted to FIT
    assert B._to_fit(1_000_000, "MTBF_h") == pytest.approx((1.0 / 1_000_000) / FIT, rel=1e-9)
    # lambda_per_h: per-hour rate / FIT
    assert B._to_fit(1e-6, "lambda_per_h") == pytest.approx(1e-6 / FIT, rel=1e-9)


def test_to_fit_nonpositive_raises():
    with pytest.raises(ValueError):
        B._to_fit(0, "FIT")
    with pytest.raises(ValueError):
        B._to_fit(-5, "FIT")


def test_to_fit_unknown_unit_raises():
    with pytest.raises(ValueError):
        B._to_fit(100, "per_year")


# ==========================================================================
# inspect_workbook
# ==========================================================================
def test_inspect_workbook_basic():
    out = B.inspect_workbook(_good_bytes())
    assert len(out["sheets"]) == 1
    s = out["sheets"][0]
    assert s["name"] == "BOM"
    assert s["header_row_index"] == 0
    assert s["headers"][0] == "Part Number"
    assert len(s["preview"]) == 3          # three data rows
    assert s["header_fingerprint"]          # non-empty


def test_inspect_workbook_detects_offset_header():
    rows = [["Reliability BOM export", None], [None, None],
            ["Part Number", "FIT"], ["PSU-1", 120]]
    out = B.inspect_workbook(_wb_bytes({"Sheet1": rows}))
    s = out["sheets"][0]
    assert s["header_row_index"] == 2
    assert s["headers"] == ["Part Number", "FIT"]


def test_inspect_workbook_empty_sheet():
    # a sheet with no rows -> empty headers/preview, blank fingerprint
    wb = Workbook()
    wb.active.title = "Empty"
    bio = io.BytesIO(); wb.save(bio)
    out = B.inspect_workbook(bio.getvalue())
    s = out["sheets"][0]
    assert s["headers"] == [] and s["preview"] == [] and s["header_fingerprint"] == ""


def test_inspect_preview_row_cap():
    header = ["Part Number", "FIT"]
    rows = [header] + [[f"P-{i}", 100 + i] for i in range(20)]
    out = B.inspect_workbook(_wb_bytes({"BOM": rows}), preview_rows=8)
    assert len(out["sheets"][0]["preview"]) == 8


# ==========================================================================
# extract_components — HAPPY PATHS
# ==========================================================================
def test_extract_happy_bom_column():
    comps, errors = B.extract_components(
        _good_bytes(), "BOM", 0, _GOOD_MAP, _GOOD_RATE, file_hash="deadbeef")
    assert errors == []
    assert len(comps) == 3
    psu = comps[0]
    assert psu["part_number"] == "PSU-1"
    assert psu["name"] == "Power Supply"
    assert psu["quantity"] == 1
    assert psu["lambda_fit"] == 120
    assert psu["dist"]["kind"] == "exponential"
    assert psu["dist"]["lambda"] == pytest.approx(120 * FIT, rel=1e-9)
    assert psu["incomplete"] is False
    assert psu["source"] == "bom_column"


def test_extract_provenance_carries_hash_sheet_and_1based_row():
    comps, _ = B.extract_components(
        _good_bytes(), "BOM", 0, _GOOD_MAP, _GOOD_RATE, file_hash="hash123")
    # first data row is Excel row 2 (header is row 1)
    assert comps[0]["provenance"] == {"file_hash": "hash123", "sheet": "BOM", "row": 2}
    assert comps[1]["provenance"]["row"] == 3


def test_extract_group_and_beta_passthrough():
    comps, _ = B.extract_components(_good_bytes(), "BOM", 0, _GOOD_MAP, _GOOD_RATE)
    sen_a = comps[1]
    assert sen_a["group_name"] == "Sensors"
    assert sen_a["beta"] == 0.05
    assert sen_a["quantity"] == 2
    # SEN-B shares the group but left its beta blank -> None
    assert comps[2]["group_name"] == "Sensors"
    assert comps[2]["beta"] is None


def test_extract_description_falls_back_to_part_number():
    rows = [["Part Number", "FIT"], ["ONLY-PART", 50]]
    comps, errors = B.extract_components(
        _wb_bytes({"BOM": rows}), "BOM", 0, {"part_number": "Part Number"}, _GOOD_RATE)
    assert errors == []
    assert comps[0]["name"] == "ONLY-PART"   # no description column -> name = part


def test_extract_manual_mode_default_fit():
    rows = [["Part Number"], ["P-1"]]
    comps, errors = B.extract_components(
        _wb_bytes({"BOM": rows}), "BOM", 0, {"part_number": "Part Number"},
        {"mode": "manual", "unit": "FIT", "default_fit": 250})
    assert errors == []
    assert comps[0]["lambda_fit"] == 250
    assert comps[0]["incomplete"] is False
    assert comps[0]["dist"]["lambda"] == pytest.approx(250 * FIT, rel=1e-9)


def test_extract_manual_mode_without_default_is_incomplete():
    rows = [["Part Number"], ["P-1"]]
    comps, errors = B.extract_components(
        _wb_bytes({"BOM": rows}), "BOM", 0, {"part_number": "Part Number"},
        {"mode": "manual", "unit": "FIT"})
    assert errors == []
    assert comps[0]["incomplete"] is True
    assert comps[0]["dist"] is None
    assert comps[0]["lambda_fit"] is None


def test_extract_mtbf_unit_conversion():
    rows = [["Part Number", "MTBF"], ["P-1", 1_000_000]]
    comps, errors = B.extract_components(
        _wb_bytes({"BOM": rows}), "BOM", 0, {"part_number": "Part Number"},
        {"mode": "bom_column", "unit": "MTBF_h", "column": "MTBF"})
    assert errors == []
    assert comps[0]["lambda_fit"] == pytest.approx((1.0 / 1_000_000) / FIT, rel=1e-9)


def test_extract_blank_rows_skipped():
    rows = [["Part Number", "FIT"], ["P-1", 100], [None, None], ["", ""], ["P-2", 200]]
    comps, errors = B.extract_components(
        _wb_bytes({"BOM": rows}), "BOM", 0, {"part_number": "Part Number"}, _GOOD_RATE)
    assert errors == []
    assert [c["part_number"] for c in comps] == ["P-1", "P-2"]


def test_extract_default_quantity_is_one():
    rows = [["Part Number", "FIT"], ["P-1", 100]]  # no quantity column mapped
    comps, _ = B.extract_components(
        _wb_bytes({"BOM": rows}), "BOM", 0, {"part_number": "Part Number"}, _GOOD_RATE)
    assert comps[0]["quantity"] == 1


# ==========================================================================
# extract_components — FAIL-CLOSED MATRIX (each returns errors, no partial import)
# ==========================================================================
def test_fail_part_number_not_mapped():
    comps, errors = B.extract_components(_good_bytes(), "BOM", 0, {"description": "Description"}, _GOOD_RATE)
    assert comps == []
    assert errors[0]["error"].startswith("Required column 'part_number'")


def test_fail_library_mode_rejected():
    comps, errors = B.extract_components(
        _good_bytes(), "BOM", 0, _GOOD_MAP, {"mode": "library", "unit": "FIT"})
    assert comps == []
    assert "library" in errors[0]["error"].lower()


def test_fail_bom_column_missing_column_key():
    comps, errors = B.extract_components(
        _good_bytes(), "BOM", 0, _GOOD_MAP, {"mode": "bom_column", "unit": "FIT"})
    assert comps == []
    assert "column required" in errors[0]["error"].lower()


def test_fail_bom_column_bad_unit():
    comps, errors = B.extract_components(
        _good_bytes(), "BOM", 0, _GOOD_MAP, {"mode": "bom_column", "unit": "per_year", "column": "FIT"})
    assert comps == []
    assert "Invalid rate unit" in errors[0]["error"]


def test_fail_sheet_not_found():
    comps, errors = B.extract_components(_good_bytes(), "NoSuchSheet", 0, _GOOD_MAP, _GOOD_RATE)
    assert comps == []
    assert "not found" in errors[0]["error"]


def test_fail_header_row_beyond_end():
    comps, errors = B.extract_components(_good_bytes(), "BOM", 999, _GOOD_MAP, _GOOD_RATE)
    assert comps == []
    assert "beyond end" in errors[0]["error"]


def test_fail_mapped_column_not_in_headers():
    bad_map = dict(_GOOD_MAP, description="Nonexistent Header")
    comps, errors = B.extract_components(_good_bytes(), "BOM", 0, bad_map, _GOOD_RATE)
    assert comps == []
    assert "not found in headers" in errors[0]["error"]


def test_fail_rate_column_not_in_headers():
    comps, errors = B.extract_components(
        _good_bytes(), "BOM", 0, _GOOD_MAP, {"mode": "bom_column", "unit": "FIT", "column": "Nope"})
    assert comps == []
    assert "not found in headers" in errors[0]["error"]


def test_fail_duplicate_part_number():
    rows = [["Part Number", "FIT"], ["DUP", 100], ["DUP", 200]]
    comps, errors = B.extract_components(
        _wb_bytes({"BOM": rows}), "BOM", 0, {"part_number": "Part Number"}, _GOOD_RATE)
    # first DUP extracted, second is an error -> errors non-empty -> route rejects all
    assert any("Duplicate part number 'DUP'" in e["error"] for e in errors)
    assert errors[0]["row"] == 3   # the second DUP, 1-based


def test_fail_missing_part_number_row():
    rows = [["Part Number", "FIT"], ["", 100], ["P-2", 200]]
    comps, errors = B.extract_components(
        _wb_bytes({"BOM": rows}), "BOM", 0, {"part_number": "Part Number"}, _GOOD_RATE)
    assert any(e["error"] == "Missing part_number" for e in errors)


def test_fail_invalid_quantity():
    rows = [["Part Number", "Qty", "FIT"], ["P-1", "abc", 100]]
    comps, errors = B.extract_components(
        _wb_bytes({"BOM": rows}), "BOM", 0,
        {"part_number": "Part Number", "quantity": "Qty"}, _GOOD_RATE)
    assert any("Invalid quantity" in e["error"] for e in errors)


def test_fail_zero_quantity():
    rows = [["Part Number", "Qty", "FIT"], ["P-1", 0, 100]]
    comps, errors = B.extract_components(
        _wb_bytes({"BOM": rows}), "BOM", 0,
        {"part_number": "Part Number", "quantity": "Qty"}, _GOOD_RATE)
    assert any("Invalid quantity" in e["error"] for e in errors)


def test_fail_missing_failure_rate():
    rows = [["Part Number", "FIT"], ["P-1", ""]]
    comps, errors = B.extract_components(
        _wb_bytes({"BOM": rows}), "BOM", 0, {"part_number": "Part Number"}, _GOOD_RATE)
    assert any("Missing failure rate" in e["error"] for e in errors)


def test_fail_invalid_failure_rate_text():
    rows = [["Part Number", "FIT"], ["P-1", "not-a-number"]]
    comps, errors = B.extract_components(
        _wb_bytes({"BOM": rows}), "BOM", 0, {"part_number": "Part Number"}, _GOOD_RATE)
    assert any("Invalid failure rate" in e["error"] for e in errors)


def test_fail_negative_failure_rate():
    # _to_fit raises on <=0 -> caught as "Invalid failure rate"
    rows = [["Part Number", "FIT"], ["P-1", -50]]
    comps, errors = B.extract_components(
        _wb_bytes({"BOM": rows}), "BOM", 0, {"part_number": "Part Number"}, _GOOD_RATE)
    assert any("Invalid failure rate" in e["error"] for e in errors)


def test_fail_no_components_when_only_header():
    # header row only, no data -> empty components, no errors (route treats empty as 422 separately)
    rows = [["Part Number", "FIT"]]
    comps, errors = B.extract_components(
        _wb_bytes({"BOM": rows}), "BOM", 0, {"part_number": "Part Number"}, _GOOD_RATE)
    assert comps == [] and errors == []


# ==========================================================================
# quirk pinned as intended: a partially-good sheet still returns the good comps
# ALONGSIDE errors. The route's fail-closed check (`if errors: reject`) is what
# prevents partial import — the parser itself does not discard the good rows.
# ==========================================================================
def test_partial_sheet_returns_both_components_and_errors():
    rows = [["Part Number", "FIT"], ["GOOD-1", 100], ["BAD-1", "xyz"], ["GOOD-2", 200]]
    comps, errors = B.extract_components(
        _wb_bytes({"BOM": rows}), "BOM", 0, {"part_number": "Part Number"}, _GOOD_RATE)
    assert {c["part_number"] for c in comps} == {"GOOD-1", "GOOD-2"}
    assert len(errors) == 1  # BAD-1
    # -> route sees errors non-empty -> rejects the ENTIRE import (tested at route tier)