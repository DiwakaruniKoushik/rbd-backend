# app/api/v1/bom.py

"""
BOM (bill-of-materials) ingestion — two-step, deterministic, auditable.

  POST /analyses/{id}/bom/inspect  (multipart file) -> sheets/headers/preview + fingerprint + suggested mapping
  POST /analyses/{id}/bom/extract  (confirmed mapping) -> components (FAIL-CLOSED on any error)
"""

from datetime import datetime, timezone

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from pydantic import BaseModel

from app.auth import verify_supabase_token
from app.config import settings
from app.db import get_database
from app.services import bom_parser
from app.utils.webhook_helper import trigger_reliability_update_webhook

router = APIRouter()

_ALLOWED_EXT = (".xlsx", ".xlsm")


def _oid(_id: str) -> ObjectId:
    try:
        return ObjectId(_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid ID")


async def _analysis_or_404(db, analysis_id):
    a = await db.reliability_analyses.find_one({"_id": _oid(analysis_id)})
    if not a:
        raise HTTPException(status_code=404, detail="Reliability analysis not found")
    return a


@router.post("/analyses/{analysis_id}/bom/inspect")
async def inspect_bom(
    analysis_id: str, file: UploadFile = File(...), user: dict = Depends(verify_supabase_token)
):
    db = await get_database()
    await _analysis_or_404(db, analysis_id)

    name = (file.filename or "").lower()
    if not name.endswith(_ALLOWED_EXT):
        raise HTTPException(status_code=400, detail="Only .xlsx / .xlsm files are supported")

    data = await file.read()
    if len(data) > settings.MAX_BOM_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.MAX_BOM_BYTES} bytes")
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        inspected = bom_parser.inspect_workbook(data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read workbook: {e}")

    sha = bom_parser.sha256_bytes(data)
    now = datetime.now(timezone.utc)
    res = await db.reliability_bom_files.insert_one({
        "analysis_id": analysis_id, "filename": file.filename, "sha256": sha,
        "size": len(data), "data": data, "created_at": now,
    })

    # suggest a saved mapping if any sheet fingerprint matches a prior import
    suggested = None
    fingerprints = [s["header_fingerprint"] for s in inspected["sheets"] if s.get("header_fingerprint")]
    if fingerprints:
        m = await db.reliability_bom_mappings.find_one(
            {"source_signature.header_fingerprint": {"$in": fingerprints}}, sort=[("version", -1)]
        )
        if m:
            suggested = {"column_map": m["column_map"], "failure_rate_source": m["failure_rate_source"],
                         "sheet": m["source_signature"].get("sheet")}

    return {"file_id": str(res.inserted_id), "sha256": sha, "sheets": inspected["sheets"],
            "suggested_mapping": suggested}


class ExtractRequest(BaseModel):
    file_id: str
    sheet: str
    header_row_index: int = 0
    column_map: dict          # {canonical_field -> source_header}, part_number required
    failure_rate_source: dict  # {mode, unit, column?, default_fit?}


@router.post("/analyses/{analysis_id}/bom/extract")
async def extract_bom(
    analysis_id: str, data: ExtractRequest, user: dict = Depends(verify_supabase_token)
):
    db = await get_database()
    a = await _analysis_or_404(db, analysis_id)

    f = await db.reliability_bom_files.find_one({"_id": _oid(data.file_id), "analysis_id": analysis_id})
    if not f:
        raise HTTPException(status_code=404, detail="Uploaded BOM file not found")

    components, errors = bom_parser.extract_components(
        bytes(f["data"]), data.sheet, data.header_row_index,
        data.column_map, data.failure_rate_source, file_hash=f["sha256"],
    )
    # FAIL-CLOSED: never import a partially-valid BOM.
    if errors:
        raise HTTPException(status_code=422, detail={"message": "BOM extraction failed", "errors": errors})
    if not components:
        raise HTTPException(status_code=422, detail={"message": "No components extracted", "errors": []})

    now = datetime.now(timezone.utc)
    # versioned, immutable mapping keyed by the header fingerprint
    fingerprint = bom_parser.header_fingerprint(list(data.column_map.values()))
    prior = await db.reliability_bom_mappings.find_one(
        {"analysis_id": analysis_id, "source_signature.header_fingerprint": fingerprint},
        sort=[("version", -1)],
    )
    version = (prior["version"] + 1) if prior else 1
    mres = await db.reliability_bom_mappings.insert_one({
        "analysis_id": analysis_id, "version": version,
        "source_signature": {"sheet": data.sheet, "header_row": data.header_row_index,
                             "header_fingerprint": fingerprint},
        "column_map": data.column_map, "failure_rate_source": data.failure_rate_source,
        "created_by": user["email"], "created_at": now,
    })
    mapping_id = str(mres.inserted_id)

    docs = []
    for c in components:
        c["provenance"]["mapping_id"] = mapping_id
        c["provenance"]["mapping_version"] = version
        docs.append({**c, "analysis_id": analysis_id, "group_id": None,
                     "created_at": now, "updated_at": now})
    result = await db.reliability_components.insert_many(docs)
    inserted_ids = result.inserted_ids  # aligned with `components` order

    # Build redundancy groups from the BOM 'group' column (parts sharing a name → one
    # parallel group; the optional 'beta' column sets the group's common-cause factor).
    from collections import OrderedDict
    grouped = OrderedDict()
    for comp, _id in zip(components, inserted_ids):
        gname = comp.get("group_name")
        if gname:
            entry = grouped.setdefault(gname, {"ids": [], "beta": None})
            entry["ids"].append(_id)
            if comp.get("beta") is not None and entry["beta"] is None:
                entry["beta"] = comp["beta"]
    groups_created = 0
    for gname, entry in grouped.items():
        if len(entry["ids"]) < 2:
            continue  # a single-member group is just a series component
        grp = await db.reliability_groups.insert_one({
            "analysis_id": analysis_id, "name": gname, "type": "parallel", "k": 1,
            "beta": float(entry["beta"] or 0.0), "position": None,
            "created_at": now, "updated_at": now,
        })
        await db.reliability_components.update_many(
            {"_id": {"$in": entry["ids"]}}, {"$set": {"group_id": str(grp.inserted_id)}}
        )
        groups_created += 1

    await trigger_reliability_update_webhook(a["project_id"], user["email"], "components", analysis_id)
    incomplete = sum(1 for c in components if c.get("incomplete"))
    return {"created": len(docs), "groups_created": groups_created, "incomplete": incomplete,
            "mapping_id": mapping_id, "mapping_version": version}
