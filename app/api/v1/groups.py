# app/api/v1/groups.py

"""
Redundancy groups (Path A). A group gathers 2+ components into a k-out-of-n block
with an optional common-cause factor beta. Members are tracked by component.group_id.
The RBD is a series backbone of ungrouped components + group blocks.
"""

from datetime import datetime, timezone
from typing import List, Optional

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.auth import verify_supabase_token
from app.db import get_database
from app.utils.webhook_helper import trigger_reliability_update_webhook

router = APIRouter()


def _oid(_id: str) -> ObjectId:
    try:
        return ObjectId(_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid ID")


def _clean_type(t: str) -> str:
    return t if t in ("parallel", "koon") else "parallel"


def _clean_beta(b) -> float:
    try:
        b = float(b)
    except (TypeError, ValueError):
        return 0.0
    return min(max(b, 0.0), 0.99)


async def _analysis_or_404(db, analysis_id):
    a = await db.reliability_analyses.find_one({"_id": _oid(analysis_id)})
    if not a:
        raise HTTPException(status_code=404, detail="Reliability analysis not found")
    return a


async def _member_ids(db, analysis_id, group_id):
    ids = []
    async for c in db.reliability_components.find({"analysis_id": analysis_id, "group_id": group_id}):
        ids.append({"id": str(c["_id"]), "name": c.get("name", "Component")})
    return ids


async def _format(db, g: dict) -> dict:
    members = await _member_ids(db, g["analysis_id"], str(g["_id"]))
    n = len(members)
    gtype = _clean_type(g.get("type", "parallel"))
    k = 1 if gtype == "parallel" else max(1, min(int(g.get("k", 1) or 1), n or 1))
    return {
        "id": str(g["_id"]),
        "analysis_id": g["analysis_id"],
        "name": g.get("name", "Group"),
        "type": gtype,
        "k": k,
        "n": n,
        "beta": float(g.get("beta", 0.0) or 0.0),
        "members": members,
    }


class CreateGroupRequest(BaseModel):
    name: str = "Redundancy group"
    type: str = "parallel"          # "parallel" (1-of-N) | "koon"
    k: int = 1
    beta: float = 0.0               # common-cause factor 0..0.99
    member_ids: List[str] = []


class UpdateGroupRequest(BaseModel):
    name: Optional[str] = None
    type: Optional[str] = None
    k: Optional[int] = None
    beta: Optional[float] = None
    member_ids: Optional[List[str]] = None  # full replacement of membership


@router.get("/analyses/{analysis_id}/groups")
async def list_groups(analysis_id: str, user: dict = Depends(verify_supabase_token)):
    db = await get_database()
    groups = [await _format(db, g) async for g in db.reliability_groups.find({"analysis_id": analysis_id})]
    return {"groups": groups}


async def _assign(db, analysis_id, member_ids, group_id):
    """Point the given components at group_id (only ones belonging to this analysis)."""
    for cid in member_ids:
        await db.reliability_components.update_one(
            {"_id": _oid(cid), "analysis_id": analysis_id}, {"$set": {"group_id": group_id}}
        )


@router.post("/analyses/{analysis_id}/groups", status_code=201)
async def create_group(analysis_id: str, data: CreateGroupRequest, user: dict = Depends(verify_supabase_token)):
    db = await get_database()
    a = await _analysis_or_404(db, analysis_id)
    now = datetime.now(timezone.utc)
    gtype = _clean_type(data.type)
    doc = {
        "analysis_id": analysis_id,
        "name": data.name,
        "type": gtype,
        "k": 1 if gtype == "parallel" else max(1, int(data.k or 1)),
        "beta": _clean_beta(data.beta),
        "position": None,
        "created_at": now,
        "updated_at": now,
    }
    res = await db.reliability_groups.insert_one(doc)
    gid = str(res.inserted_id)
    await _assign(db, analysis_id, data.member_ids, gid)
    doc["_id"] = res.inserted_id
    await trigger_reliability_update_webhook(a["project_id"], user["email"], "rbd", analysis_id)
    return {"group": await _format(db, doc)}


@router.patch("/groups/{group_id}")
async def update_group(group_id: str, data: UpdateGroupRequest, user: dict = Depends(verify_supabase_token)):
    db = await get_database()
    g = await db.reliability_groups.find_one({"_id": _oid(group_id)})
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    analysis_id = g["analysis_id"]

    updates = {"updated_at": datetime.now(timezone.utc)}
    if data.name is not None:
        updates["name"] = data.name
    if data.type is not None:
        updates["type"] = _clean_type(data.type)
    if data.k is not None:
        updates["k"] = max(1, int(data.k))
    if data.beta is not None:
        updates["beta"] = _clean_beta(data.beta)
    # a parallel group is always k=1
    if updates.get("type", g.get("type")) == "parallel":
        updates["k"] = 1

    if data.member_ids is not None:
        # clear current members, then assign the new set
        await db.reliability_components.update_many(
            {"analysis_id": analysis_id, "group_id": group_id}, {"$set": {"group_id": None}}
        )
        await _assign(db, analysis_id, data.member_ids, group_id)

    g = await db.reliability_groups.find_one_and_update(
        {"_id": _oid(group_id)}, {"$set": updates}, return_document=True
    )
    a = await db.reliability_analyses.find_one({"_id": _oid(analysis_id)})
    if a:
        await trigger_reliability_update_webhook(a["project_id"], user["email"], "rbd", analysis_id)
    return {"group": await _format(db, g)}


@router.delete("/groups/{group_id}")
async def delete_group(group_id: str, user: dict = Depends(verify_supabase_token)):
    db = await get_database()
    g = await db.reliability_groups.find_one({"_id": _oid(group_id)})
    if not g:
        raise HTTPException(status_code=404, detail="Group not found")
    analysis_id = g["analysis_id"]
    # ungroup members, then delete the group
    await db.reliability_components.update_many(
        {"analysis_id": analysis_id, "group_id": group_id}, {"$set": {"group_id": None}}
    )
    await db.reliability_groups.delete_one({"_id": _oid(group_id)})
    a = await db.reliability_analyses.find_one({"_id": _oid(analysis_id)})
    if a:
        await trigger_reliability_update_webhook(a["project_id"], user["email"], "rbd", analysis_id)
    return {"message": "Group deleted", "group_id": group_id}
