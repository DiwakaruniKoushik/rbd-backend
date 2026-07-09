# app/api/v1/architecture.py

"""
Architecture-diagram import (AI vision, human-confirmed).

  POST /analyses/{id}/architecture/extract  (image) -> proposed components + connectivity + order
                                                        (NOTHING is persisted — a reviewable draft)
  POST /analyses/{id}/architecture/commit    {components:[...with rates...]} -> creates components

The vision model only proposes structure; the user reviews the list, fills in failure
rates, and confirms redundancy (via the groups UI) before the deterministic engine runs.
"""

import base64
from datetime import datetime, timezone
from typing import List, Optional

from bson import ObjectId
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.auth import verify_supabase_token
from app.config import settings
from app.db import get_database
from app.services.architecture_extract import extract_architecture, derive_structure
from app.services.engine import exp_from_fit
from app.utils.webhook_helper import trigger_reliability_update_webhook

router = APIRouter()

_ALLOWED_IMAGE = {
    "image/png": "image/png",
    "image/jpeg": "image/jpeg",
    "image/jpg": "image/jpeg",
    "image/webp": "image/webp",
    "image/gif": "image/gif",
}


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


@router.post("/analyses/{analysis_id}/architecture/extract")
async def extract(analysis_id: str, file: UploadFile = File(...), user: dict = Depends(verify_supabase_token)):
    """AI vision → a proposed component list + connectivity. Nothing is persisted here."""
    db = await get_database()
    await _analysis_or_404(db, analysis_id)

    if not settings.ANTHROPIC_API_KEY:
        raise HTTPException(status_code=503, detail="Architecture extraction is not configured (no AI key)")

    media_type = _ALLOWED_IMAGE.get((file.content_type or "").lower())
    if not media_type:
        raise HTTPException(status_code=400, detail="Upload a PNG, JPEG, WEBP, or GIF image of the diagram")

    data = await file.read()
    if len(data) > settings.MAX_BOM_BYTES:
        raise HTTPException(status_code=413, detail=f"Image exceeds {settings.MAX_BOM_BYTES} bytes")
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        extracted = await extract_architecture(base64.b64encode(data).decode(), media_type)
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))

    structure = derive_structure(extracted)
    if not structure["components"]:
        raise HTTPException(status_code=422, detail="No components could be read from the diagram")
    return {
        **structure,
        "message": "Draft extracted. Review the components, set failure rates, then confirm.",
    }


class CommitComponent(BaseModel):
    name: str
    type: str = ""
    part_number: str = ""
    quantity: int = 1
    lambda_fit: Optional[float] = None  # FIT; None -> component is incomplete until a rate is set
    mttr_hours: float = 0.0


class CommitRequest(BaseModel):
    components: List[CommitComponent]


@router.post("/analyses/{analysis_id}/architecture/commit")
async def commit(analysis_id: str, data: CommitRequest, user: dict = Depends(verify_supabase_token)):
    """Create the reviewed components (in series order). Redundancy is set afterwards via groups."""
    db = await get_database()
    a = await _analysis_or_404(db, analysis_id)
    if not data.components:
        raise HTTPException(status_code=422, detail="No components to create")

    now = datetime.now(timezone.utc)
    docs = []
    for i, c in enumerate(data.components):
        has_rate = c.lambda_fit is not None and c.lambda_fit > 0
        docs.append({
            "analysis_id": analysis_id,
            "name": c.name,
            "part_number": c.part_number,
            "quantity": max(1, c.quantity),
            "lambda_fit": c.lambda_fit if has_rate else None,
            "dist": exp_from_fit(c.lambda_fit) if has_rate else None,
            "mttr_hours": c.mttr_hours,
            "group_id": None,
            "position": i,
            "incomplete": not has_rate,
            "source": "architecture",
            "provenance": {"source": "architecture-vision", "type": c.type},
            "created_at": now,
            "updated_at": now,
        })
    await db.reliability_components.insert_many(docs)
    await trigger_reliability_update_webhook(a["project_id"], user["email"], "components", analysis_id)
    incomplete = sum(1 for c in data.components if not (c.lambda_fit and c.lambda_fit > 0))
    return {"created": len(docs), "incomplete": incomplete}
