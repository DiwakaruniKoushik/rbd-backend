# app/api/v1/solve.py

"""
The compute endpoint. Assembles the stored system and returns the full result set
that powers every tab: R(t)/MTTF/availability, critical parts, and warranty.

Deterministic: same components + RBD + config -> identical output (see `hash`).
"""

from datetime import datetime, timezone
from typing import Optional

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException

from app.auth import verify_supabase_token
from app.db import get_database
from app.services.analysis_config import get_config, warranty_hours
from app.services.engine import solve_bundle, deterministic_hash
from app.services.loader import build_system_for_analysis

router = APIRouter()


def _oid(_id: str) -> ObjectId:
    try:
        return ObjectId(_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid analysis ID")


@router.get("/analyses/{analysis_id}/solve")
async def solve(
    analysis_id: str,
    fleet: Optional[int] = None,
    years: Optional[float] = None,
    hours_per_day: Optional[float] = None,
    cost: Optional[float] = None,
    user: dict = Depends(verify_supabase_token),
):
    """Compute the reliability result set. Query params override fleet/warranty for what-if."""
    db = await get_database()
    a = await db.reliability_analyses.find_one({"_id": _oid(analysis_id)})
    if not a:
        raise HTTPException(status_code=404, detail="Reliability analysis not found")

    cfg = get_config(a)
    if fleet is not None:
        cfg["fleet"] = fleet
    if years is not None:
        cfg["warranty_years"] = years
    if hours_per_day is not None:
        cfg["hours_per_day"] = hours_per_day
    if cost is not None:
        cfg["cost_per_claim"] = cost

    system, meta = await build_system_for_analysis(db, analysis_id)
    if system is None:
        return {"empty": True, "meta": meta, "config": cfg,
                "message": "Add components (or seed the DCU demo) to compute results."}

    wh = warranty_hours(cfg)
    bundle = solve_bundle(system, cfg["fleet"], wh, cfg["cost_per_claim"])
    # expose the full config (warranty_years / hours_per_day / cost / fleet) + derived
    # warranty_hours, so the UI can seed its inputs and compute times consistently.
    bundle["config"] = {**cfg, "warranty_hours": wh}
    bundle["meta"] = meta
    bundle["hash"] = deterministic_hash({"system": system, "cfg": cfg})

    # persist latest result snapshot (upsert)
    await db.reliability_results.replace_one(
        {"analysis_id": analysis_id},
        {"analysis_id": analysis_id, "hash": bundle["hash"], "config": cfg,
         "mttf_hours": bundle["mttf_hours"], "updated_at": datetime.now(timezone.utc)},
        upsert=True,
    )
    return bundle
