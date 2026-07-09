# app/api/v1/field_update.py

"""
In-field updates (Step 5) — store life/field data for a component, re-fit its life
distribution (Weibull, MLE with censoring), and recompute the whole pipeline.
"""

from datetime import datetime, timezone
from typing import List, Optional

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.auth import verify_supabase_token
from app.db import get_database
from app.services.analysis_config import get_config, warranty_hours
from app.services.engine import apply_field_update, apply_field_update_count, mttf_dist
from app.services.loader import build_system_for_analysis
from app.utils.webhook_helper import trigger_reliability_update_webhook

router = APIRouter()


def _oid(_id: str) -> ObjectId:
    try:
        return ObjectId(_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid ID")


class LifeRecord(BaseModel):
    time: float
    censored: bool = False
    failure_mode: Optional[str] = None


class SaveLifeDataRequest(BaseModel):
    component_id: str
    records: List[LifeRecord]


class FieldUpdateRequest(BaseModel):
    component_id: str
    mode: str = "count"                 # "count" (observed n/units/hours) | "life" (stored Weibull data)
    failures: Optional[float] = None    # count mode
    units: Optional[int] = None         # count mode
    hours: Optional[float] = None       # count mode: operating hours per unit
    apply: bool = False


async def _analysis_or_404(db, analysis_id):
    a = await db.reliability_analyses.find_one({"_id": _oid(analysis_id)})
    if not a:
        raise HTTPException(status_code=404, detail="Reliability analysis not found")
    return a


@router.get("/analyses/{analysis_id}/life-data")
async def get_life_data(analysis_id: str, component_id: str, user: dict = Depends(verify_supabase_token)):
    db = await get_database()
    doc = await db.reliability_life_data.find_one({"analysis_id": analysis_id, "component_id": component_id})
    return {"component_id": component_id, "records": (doc or {}).get("records", [])}


@router.post("/analyses/{analysis_id}/life-data")
async def save_life_data(analysis_id: str, data: SaveLifeDataRequest, user: dict = Depends(verify_supabase_token)):
    db = await get_database()
    await _analysis_or_404(db, analysis_id)
    records = [r.model_dump() for r in data.records]
    await db.reliability_life_data.replace_one(
        {"analysis_id": analysis_id, "component_id": data.component_id},
        {"analysis_id": analysis_id, "component_id": data.component_id,
         "records": records, "updated_at": datetime.now(timezone.utc)},
        upsert=True,
    )
    return {"component_id": data.component_id, "count": len(records)}


@router.post("/analyses/{analysis_id}/field-update")
async def field_update(analysis_id: str, data: FieldUpdateRequest, user: dict = Depends(verify_supabase_token)):
    db = await get_database()
    a = await _analysis_or_404(db, analysis_id)

    system, meta = await build_system_for_analysis(db, analysis_id)
    if system is None or data.component_id not in {c["id"] for c in system["components"]}:
        raise HTTPException(status_code=400, detail="Component is not part of the current computable system")

    cfg = get_config(a)
    wh = warranty_hours(cfg)

    try:
        if data.mode == "life":
            ld = await db.reliability_life_data.find_one(
                {"analysis_id": analysis_id, "component_id": data.component_id})
            records = (ld or {}).get("records", [])
            if not records:
                raise HTTPException(status_code=400,
                                    detail="No life/field data stored for this component. Use count mode, or add life data first.")
            if not any(not r.get("censored") for r in records):
                raise HTTPException(status_code=400, detail="Need at least one failure (uncensored) record to fit")
            result = apply_field_update(system, data.component_id, records, cfg["fleet"], wh, cfg["cost_per_claim"])
        else:  # count mode — observed failures over a fleet's operating hours
            if data.failures is None or data.units is None or data.hours is None:
                raise HTTPException(status_code=400,
                                    detail="Count mode requires failures, units, and operating hours per unit")
            result = apply_field_update_count(
                system, data.component_id, data.failures, data.units, data.hours,
                cfg["fleet"], wh, cfg["cost_per_claim"])
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if data.apply:
        new_dist = result["updated_dist"]["dist"]
        await db.reliability_components.update_one(
            {"_id": _oid(data.component_id)},
            {"$set": {"dist": new_dist, "lambda_fit": round((1.0 / mttf_dist(new_dist)) / 1e-9, 3),
                      "incomplete": False, "source": "field-fitted",
                      "updated_at": datetime.now(timezone.utc)}},
        )
        await trigger_reliability_update_webhook(a["project_id"], user["email"], "field_update", analysis_id)

    result["applied"] = data.apply
    return result
