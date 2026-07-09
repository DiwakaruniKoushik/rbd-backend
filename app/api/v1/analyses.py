# app/api/v1/analyses.py

"""
Reliability Analysis CRUD + fleet/warranty config + a demo seed.

An analysis is the project-scoped container holding components, the RBD structure,
life/field data, and computed results. Multiple analyses per project.
"""

from datetime import datetime, timezone
from typing import Optional

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.auth import verify_supabase_token
from app.db import get_database
from app.services.analysis_config import DEFAULT_CONFIG, get_config
from app.services.engine import exp_from_fit
from app.utils.webhook_helper import trigger_reliability_update_webhook

router = APIRouter()

CHILD_COLLECTIONS = [
    "reliability_components",
    "reliability_groups",
    "reliability_rbd",
    "reliability_life_data",
    "reliability_bom_files",
    "reliability_bom_mappings",
    "reliability_results",
]


class CreateAnalysisRequest(BaseModel):
    project_id: str
    name: str = "Untitled Reliability Analysis"


class AnalysisConfig(BaseModel):
    fleet: Optional[int] = None
    warranty_years: Optional[float] = None
    hours_per_day: Optional[float] = None
    cost_per_claim: Optional[float] = None


class UpdateAnalysisRequest(BaseModel):
    name: Optional[str] = None
    config: Optional[AnalysisConfig] = None


def _oid(analysis_id: str) -> ObjectId:
    try:
        return ObjectId(analysis_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid analysis ID")


def _format(a: dict) -> dict:
    return {
        "id": str(a["_id"]),
        "project_id": a["project_id"],
        "name": a.get("name", "Untitled Reliability Analysis"),
        "status": a.get("status", "draft"),
        "config": get_config(a),
        "created_at": a["created_at"].isoformat(),
        "updated_at": a["updated_at"].isoformat(),
    }


@router.get("/projects/{project_id}/analyses")
async def list_analyses(project_id: str, user: dict = Depends(verify_supabase_token)):
    db = await get_database()
    cursor = db.reliability_analyses.find({"project_id": project_id}).sort("updated_at", -1)
    analyses = [_format(a) async for a in cursor]
    return {"analyses": analyses, "total": len(analyses)}


@router.get("/analyses/{analysis_id}")
async def get_analysis(analysis_id: str, user: dict = Depends(verify_supabase_token)):
    db = await get_database()
    a = await db.reliability_analyses.find_one({"_id": _oid(analysis_id)})
    if not a:
        raise HTTPException(status_code=404, detail="Reliability analysis not found")
    return {"analysis": _format(a)}


@router.post("/projects/{project_id}/analyses", status_code=201)
async def create_analysis(
    project_id: str,
    data: CreateAnalysisRequest,
    user: dict = Depends(verify_supabase_token),
):
    db = await get_database()
    now = datetime.now(timezone.utc)
    doc = {
        "project_id": project_id,
        "name": data.name,
        "status": "draft",
        "config": dict(DEFAULT_CONFIG),
        "created_by": user["email"],
        "created_at": now,
        "updated_at": now,
    }
    result = await db.reliability_analyses.insert_one(doc)
    doc["_id"] = result.inserted_id
    await trigger_reliability_update_webhook(project_id, user["email"], "analysis", str(result.inserted_id))
    return {"analysis": _format(doc)}


@router.patch("/analyses/{analysis_id}")
async def update_analysis(
    analysis_id: str,
    data: UpdateAnalysisRequest,
    user: dict = Depends(verify_supabase_token),
):
    db = await get_database()
    updates = {"updated_at": datetime.now(timezone.utc)}
    if data.name is not None:
        updates["name"] = data.name
    if data.config is not None:
        for k, v in data.config.model_dump(exclude_none=True).items():
            updates[f"config.{k}"] = v

    a = await db.reliability_analyses.find_one_and_update(
        {"_id": _oid(analysis_id)}, {"$set": updates}, return_document=True
    )
    if not a:
        raise HTTPException(status_code=404, detail="Reliability analysis not found")
    await trigger_reliability_update_webhook(a["project_id"], user["email"], "warranty", analysis_id)
    return {"analysis": _format(a)}


@router.delete("/analyses/{analysis_id}")
async def delete_analysis(analysis_id: str, user: dict = Depends(verify_supabase_token)):
    db = await get_database()
    a = await db.reliability_analyses.find_one({"_id": _oid(analysis_id)})
    if not a:
        raise HTTPException(status_code=404, detail="Reliability analysis not found")
    for coll in CHILD_COLLECTIONS:
        await db[coll].delete_many({"analysis_id": analysis_id})
    await db.reliability_analyses.delete_one({"_id": _oid(analysis_id)})
    await trigger_reliability_update_webhook(a["project_id"], user["email"], "analysis", analysis_id)
    return {"message": "Analysis deleted", "analysis_id": analysis_id}


# --------------------------------------------------------------------------
# Demo seed — populate a Train Door Control Unit so every tab is testable at once
# --------------------------------------------------------------------------
# Small demo: a Train Door Control Unit — 3 series components + a 1-out-of-2
# redundant sensor pair. Deliberately compact so it's easy to show/explain.
_DCU_COMPONENTS = [
    ("psu", "Power Supply", 120, 4, False),
    ("ctrl", "Controller", 80, 3, False),
    ("drv", "Motor Driver", 200, 6, False),
    ("sen_a", "Position Sensor A", 80, 2, True),
    ("sen_b", "Position Sensor B", 80, 2, True),
]
_DCU_DRV_FIELD = (
    [{"time": h, "censored": False} for h in
     [5200, 6100, 6800, 7300, 7700, 8100, 8700, 9200, 9500, 9900, 10400, 11200, 12000, 12800, 13500]]
    + [{"time": 14600, "censored": True} for _ in range(45)]
)


@router.post("/analyses/{analysis_id}/seed-dcu")
async def seed_dcu(analysis_id: str, user: dict = Depends(verify_supabase_token)):
    """Populate this analysis with the Train Door Control Unit example (components + RBD + field data)."""
    db = await get_database()
    a = await db.reliability_analyses.find_one({"_id": _oid(analysis_id)})
    if not a:
        raise HTTPException(status_code=404, detail="Reliability analysis not found")

    # clear any existing children
    for coll in CHILD_COLLECTIONS:
        await db[coll].delete_many({"analysis_id": analysis_id})

    now = datetime.now(timezone.utc)
    key_to_id = {}
    for key, name, fit, mttr, redundant in _DCU_COMPONENTS:
        doc = {
            "analysis_id": analysis_id,
            "name": name,
            "part_number": key.upper(),
            "quantity": 1,
            "dist": exp_from_fit(fit),
            "lambda_fit": float(fit),
            "mttr_hours": float(mttr),
            "role": "parallel" if redundant else "series",
            "redundant": redundant,
            "incomplete": False,
            "source": "seed",
            "provenance": {"source": "seed-dcu"},
            "created_at": now,
            "updated_at": now,
        }
        res = await db.reliability_components.insert_one(doc)
        key_to_id[key] = str(res.inserted_id)

    # the two position sensors form a 1-out-of-2 group with a small common-cause factor
    grp = await db.reliability_groups.insert_one({
        "analysis_id": analysis_id, "name": "Position sensors",
        "type": "parallel", "k": 1, "beta": 0.05, "position": 100,
        "created_at": now, "updated_at": now,
    })
    gid = str(grp.inserted_id)
    await db.reliability_components.update_many(
        {"_id": {"$in": [_oid(key_to_id["sen_a"]), _oid(key_to_id["sen_b"])]}},
        {"$set": {"group_id": gid}},
    )

    # sample field data for the Motor Driver (reveals wear-out on field-update)
    await db.reliability_life_data.insert_one({
        "analysis_id": analysis_id,
        "component_id": key_to_id["drv"],
        "records": _DCU_DRV_FIELD,
        "created_at": now,
    })

    await db.reliability_analyses.update_one(
        {"_id": _oid(analysis_id)},
        {"$set": {"status": "ready", "name": a.get("name") or "DCU Reliability", "updated_at": now}},
    )
    await trigger_reliability_update_webhook(a["project_id"], user["email"], "components", analysis_id)
    return {"message": "Seeded Train Door Control Unit", "components": len(_DCU_COMPONENTS),
            "drv_component_id": key_to_id["drv"]}
