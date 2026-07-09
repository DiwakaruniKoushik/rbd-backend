# app/api/v1/components.py

"""Component CRUD for a reliability analysis (manual entry + BOM-extracted parts)."""

from datetime import datetime, timezone
from typing import Optional

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.auth import verify_supabase_token
from app.db import get_database
from app.services.engine import exp_from_fit, mttf_dist, FIT
from app.utils.webhook_helper import trigger_reliability_update_webhook

router = APIRouter()


def _resolve_dist(dist_kind, lambda_fit, beta, eta):
    """
    Build (dist, lambda_fit_for_display, incomplete) from a distribution spec.
      - exponential: needs lambda_fit (FIT).
      - weibull: needs beta>0 and eta>0; the stored lambda_fit is the *equivalent*
        1/MTTF in FIT, kept only so the table/System-FIT can show a single rate.
    """
    kind = (dist_kind or "exponential").lower()
    if kind == "weibull":
        if beta and beta > 0 and eta and eta > 0:
            dist = {"kind": "weibull", "beta": float(beta), "eta": float(eta)}
            return dist, round((1.0 / mttf_dist(dist)) / FIT, 3), False
        return None, None, True
    # exponential (default)
    if lambda_fit is not None and lambda_fit > 0:
        return exp_from_fit(float(lambda_fit)), float(lambda_fit), False
    return None, None, True


def _oid(_id: str) -> ObjectId:
    try:
        return ObjectId(_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid ID")


def _role_of(c: dict) -> str:
    return c.get("role") or ("parallel" if c.get("redundant") else "series")


def _format(c: dict) -> dict:
    role = _role_of(c)
    dist = c.get("dist") or {}
    return {
        "id": str(c["_id"]),
        "analysis_id": c["analysis_id"],
        "name": c.get("name", "Component"),
        "part_number": c.get("part_number", ""),
        "quantity": int(c.get("quantity", 1) or 1),
        "lambda_fit": c.get("lambda_fit"),
        "dist": c.get("dist"),
        "dist_kind": dist.get("kind"),
        "beta": dist.get("beta"),
        "eta": dist.get("eta"),
        "mttf_hours": mttf_dist(dist) if dist else None,
        "mttr_hours": float(c.get("mttr_hours", 0.0) or 0.0),
        "role": role,
        "redundant": role == "parallel",
        "group_id": str(c["group_id"]) if c.get("group_id") else None,
        "incomplete": bool(c.get("incomplete", False)),
        "source": c.get("source", "manual"),
        "provenance": c.get("provenance"),
    }


class CreateComponentRequest(BaseModel):
    name: str
    part_number: str = ""
    quantity: int = 1
    dist_kind: str = "exponential"      # "exponential" | "weibull"
    lambda_fit: Optional[float] = None  # FIT (exponential)
    beta: Optional[float] = None        # Weibull shape
    eta: Optional[float] = None         # Weibull scale (hours)
    mttr_hours: float = 0.0
    role: str = "series"  # "series" | "parallel"


class UpdateComponentRequest(BaseModel):
    name: Optional[str] = None
    part_number: Optional[str] = None
    quantity: Optional[int] = None
    dist_kind: Optional[str] = None
    lambda_fit: Optional[float] = None
    beta: Optional[float] = None
    eta: Optional[float] = None
    mttr_hours: Optional[float] = None
    role: Optional[str] = None


async def _analysis_or_404(db, analysis_id):
    a = await db.reliability_analyses.find_one({"_id": _oid(analysis_id)})
    if not a:
        raise HTTPException(status_code=404, detail="Reliability analysis not found")
    return a


@router.get("/analyses/{analysis_id}/components")
async def list_components(analysis_id: str, user: dict = Depends(verify_supabase_token)):
    db = await get_database()
    cursor = db.reliability_components.find({"analysis_id": analysis_id}).sort("created_at", 1)
    return {"components": [_format(c) async for c in cursor]}


@router.post("/analyses/{analysis_id}/components", status_code=201)
async def create_component(
    analysis_id: str, data: CreateComponentRequest, user: dict = Depends(verify_supabase_token)
):
    db = await get_database()
    a = await _analysis_or_404(db, analysis_id)
    now = datetime.now(timezone.utc)
    role = data.role if data.role in ("series", "parallel") else "series"
    dist, lam_disp, incomplete = _resolve_dist(data.dist_kind, data.lambda_fit, data.beta, data.eta)
    doc = {
        "analysis_id": analysis_id,
        "name": data.name,
        "part_number": data.part_number,
        "quantity": max(1, data.quantity),
        "lambda_fit": lam_disp,
        "dist": dist,
        "mttr_hours": data.mttr_hours,
        "role": role,
        "redundant": role == "parallel",
        "incomplete": incomplete,
        "source": "manual",
        "provenance": {"source": "manual"},
        "created_at": now,
        "updated_at": now,
    }
    res = await db.reliability_components.insert_one(doc)
    doc["_id"] = res.inserted_id
    await trigger_reliability_update_webhook(a["project_id"], user["email"], "components", analysis_id)
    return {"component": _format(doc)}


@router.patch("/components/{component_id}")
async def update_component(
    component_id: str, data: UpdateComponentRequest, user: dict = Depends(verify_supabase_token)
):
    db = await get_database()
    c = await db.reliability_components.find_one({"_id": _oid(component_id)})
    if not c:
        raise HTTPException(status_code=404, detail="Component not found")

    updates = {"updated_at": datetime.now(timezone.utc)}
    payload = data.model_dump(exclude_none=True)
    for k in ("name", "part_number", "mttr_hours"):
        if k in payload:
            updates[k] = payload[k]
    if "quantity" in payload:
        updates["quantity"] = max(1, int(payload["quantity"]))
    if "role" in payload and payload["role"] in ("series", "parallel"):
        updates["role"] = payload["role"]
        updates["redundant"] = payload["role"] == "parallel"
    if any(k in payload for k in ("dist_kind", "lambda_fit", "beta", "eta")):
        existing = c.get("dist") or {}
        kind = payload.get("dist_kind") or existing.get("kind") or "exponential"
        lam = payload.get("lambda_fit", c.get("lambda_fit"))
        beta = payload.get("beta", existing.get("beta"))
        eta = payload.get("eta", existing.get("eta"))
        dist, lam_disp, incomplete = _resolve_dist(kind, lam, beta, eta)
        updates["dist"] = dist
        updates["lambda_fit"] = lam_disp
        updates["incomplete"] = incomplete

    c = await db.reliability_components.find_one_and_update(
        {"_id": _oid(component_id)}, {"$set": updates}, return_document=True
    )
    a = await db.reliability_analyses.find_one({"_id": _oid(c["analysis_id"])})
    if a:
        await trigger_reliability_update_webhook(a["project_id"], user["email"], "components", c["analysis_id"])
    return {"component": _format(c)}


@router.delete("/components/{component_id}")
async def delete_component(component_id: str, user: dict = Depends(verify_supabase_token)):
    db = await get_database()
    c = await db.reliability_components.find_one({"_id": _oid(component_id)})
    if not c:
        raise HTTPException(status_code=404, detail="Component not found")
    await db.reliability_components.delete_one({"_id": _oid(component_id)})
    a = await db.reliability_analyses.find_one({"_id": _oid(c["analysis_id"])})
    if a:
        await trigger_reliability_update_webhook(a["project_id"], user["email"], "components", c["analysis_id"])
    return {"message": "Component deleted", "component_id": component_id}
