"""
BOM (bill-of-materials) ingestion — deterministic, auditable.

Two steps:
  inspect_workbook(bytes)  -> sheets, detected header row, headers, preview, fingerprint
  extract_components(...)   -> canonical components from a HUMAN-CONFIRMED column mapping

Design notes:
- openpyxl only (no pandas), read_only + data_only.
- FAIL-CLOSED: any missing/invalid/negative rate, unmapped required column, or duplicate
  part number is an error — we never silently default a failure rate (unlike the FMEDA parser).
- Every extracted component carries provenance back to (file_hash, sheet, row).
"""

import hashlib
import io
from typing import Dict, List, Optional, Tuple

from openpyxl import load_workbook

from app.services.engine import exp_from_fit, FIT

CANONICAL_FIELDS = ["part_number", "description", "quantity", "reference_designator", "group", "beta"]
RATE_UNITS = {"FIT", "MTBF_h", "lambda_per_h"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _norm(v) -> str:
    return str(v).strip() if v is not None else ""


def header_fingerprint(headers: List[str]) -> str:
    norm = sorted(h.strip().lower() for h in headers if h and str(h).strip())
    return hashlib.sha256("|".join(norm).encode()).hexdigest()


def _detect_header_row(rows: List[list]) -> int:
    """First row with >= 2 non-empty cells is treated as the header row."""
    for i, row in enumerate(rows):
        non_empty = sum(1 for c in row if _norm(c))
        if non_empty >= 2:
            return i
    return 0


def inspect_workbook(data: bytes, preview_rows: int = 8) -> dict:
    """Return sheet metadata: name, header row, headers, a small preview, and a fingerprint."""
    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    sheets = []
    for ws in wb.worksheets:
        rows = []
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            rows.append(list(row))
            if i >= 50:  # only need the top of the sheet to detect headers + preview
                break
        if not rows:
            sheets.append({"name": ws.title, "header_row_index": 0, "headers": [],
                           "preview": [], "header_fingerprint": ""})
            continue
        hidx = _detect_header_row(rows)
        headers = [_norm(c) for c in rows[hidx]]
        preview = [[_norm(c) for c in r] for r in rows[hidx + 1: hidx + 1 + preview_rows]]
        sheets.append({
            "name": ws.title,
            "header_row_index": hidx,
            "headers": headers,
            "preview": preview,
            "header_fingerprint": header_fingerprint(headers),
        })
    wb.close()
    return {"sheets": sheets}


def _to_fit(value, unit: str) -> float:
    v = float(value)
    if v <= 0:
        raise ValueError("failure-rate value must be positive")
    if unit == "FIT":
        return v
    if unit == "MTBF_h":
        return (1.0 / v) / FIT
    if unit == "lambda_per_h":
        return v / FIT
    raise ValueError(f"unknown rate unit: {unit}")


def extract_components(
    data: bytes,
    sheet: str,
    header_row_index: int,
    column_map: Dict[str, str],
    failure_rate_source: dict,
    file_hash: Optional[str] = None,
) -> Tuple[List[dict], List[dict]]:
    """
    Extract canonical components from a confirmed mapping.

    column_map: {canonical_field -> source_header}. `part_number` is required.
    failure_rate_source: {"mode": "bom_column"|"manual"|"library",
                          "unit": "FIT"|"MTBF_h"|"lambda_per_h",
                          "column": <header>,        # required when mode == bom_column
                          "default_fit": <number>}   # optional for mode == manual
    Returns (components, errors). Non-empty errors => the caller must reject the import.
    """
    errors: List[dict] = []
    if "part_number" not in column_map or not column_map["part_number"]:
        return [], [{"row": None, "error": "Required column 'part_number' is not mapped"}]

    mode = failure_rate_source.get("mode", "manual")
    unit = failure_rate_source.get("unit", "FIT")
    rate_col = failure_rate_source.get("column")
    if mode == "library":
        return [], [{"row": None, "error": "Standard-library failure-rate lookup is not available in v1"}]
    if mode == "bom_column":
        if not rate_col:
            return [], [{"row": None, "error": "failure_rate_source.column required for mode 'bom_column'"}]
        if unit not in RATE_UNITS:
            return [], [{"row": None, "error": f"Invalid rate unit '{unit}'"}]

    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    if sheet not in wb.sheetnames:
        wb.close()
        return [], [{"row": None, "error": f"Sheet '{sheet}' not found"}]
    ws = wb[sheet]

    all_rows = [list(r) for r in ws.iter_rows(values_only=True)]
    wb.close()
    if header_row_index >= len(all_rows):
        return [], [{"row": None, "error": "header_row_index beyond end of sheet"}]

    headers = [_norm(c) for c in all_rows[header_row_index]]
    idx = {h: i for i, h in enumerate(headers)}

    # validate that every mapped source header actually exists
    for canonical, src in column_map.items():
        if src and src not in idx:
            return [], [{"row": None, "error": f"Mapped column '{src}' (for {canonical}) not found in headers"}]
    if mode == "bom_column" and rate_col not in idx:
        return [], [{"row": None, "error": f"Rate column '{rate_col}' not found in headers"}]

    def cell(row, canonical):
        src = column_map.get(canonical)
        if not src:
            return None
        return row[idx[src]] if idx[src] < len(row) else None

    components: List[dict] = []
    seen_parts = set()
    for r_i in range(header_row_index + 1, len(all_rows)):
        row = all_rows[r_i]
        if not any(_norm(c) for c in row):
            continue  # skip fully blank rows
        excel_row = r_i + 1  # 1-based for humans

        part = _norm(cell(row, "part_number"))
        if not part:
            errors.append({"row": excel_row, "error": "Missing part_number"})
            continue
        if part in seen_parts:
            errors.append({"row": excel_row, "error": f"Duplicate part number '{part}'"})
            continue
        seen_parts.add(part)

        name = _norm(cell(row, "description")) or part

        qty_raw = cell(row, "quantity")
        try:
            quantity = int(float(qty_raw)) if _norm(qty_raw) else 1
            if quantity < 1:
                raise ValueError()
        except (ValueError, TypeError):
            errors.append({"row": excel_row, "error": f"Invalid quantity '{qty_raw}'"})
            continue

        dist = None
        lambda_fit = None
        incomplete = False
        if mode == "bom_column":
            raw = row[idx[rate_col]] if idx[rate_col] < len(row) else None
            if not _norm(raw):
                errors.append({"row": excel_row, "error": f"Missing failure rate for '{part}'"})
                continue
            try:
                lambda_fit = _to_fit(raw, unit)
            except (ValueError, TypeError):
                errors.append({"row": excel_row, "error": f"Invalid failure rate '{raw}' for '{part}'"})
                continue
            dist = exp_from_fit(lambda_fit)
        else:  # manual — rate to be entered in the UI; component is incomplete until then
            default_fit = failure_rate_source.get("default_fit")
            if default_fit:
                lambda_fit = float(default_fit)
                dist = exp_from_fit(lambda_fit)
            else:
                incomplete = True

        group_name = _norm(cell(row, "group")) or None
        beta_raw = _norm(cell(row, "beta"))
        try:
            beta = float(beta_raw) if beta_raw else None
        except ValueError:
            beta = None
        components.append({
            "name": name,
            "part_number": part,
            "reference_designator": _norm(cell(row, "reference_designator")),
            "quantity": quantity,
            "group_name": group_name,
            "beta": beta,
            "dist": dist,
            "lambda_fit": lambda_fit,
            "mttr_hours": 0.0,
            "redundant": False,
            "incomplete": incomplete,
            "source": mode,
            "provenance": {"file_hash": file_hash, "sheet": sheet, "row": excel_row},
        })

    return components, errors
