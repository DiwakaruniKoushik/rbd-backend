# app/api/v1/rbd.py

"""Get / save the Reliability Block Diagram structure for an analysis."""

from datetime import datetime, timezone

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.auth import verify_supabase_token
from app.db import get_database
from app.services.engine import build_rbd_from_groups, block_mttf, mttf_dist
from app.services.loader import _refs, load_groups
from app.utils.webhook_helper import trigger_reliability_update_webhook

router = APIRouter()


def _oid(_id: str) -> ObjectId:
    try:
        return ObjectId(_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid analysis ID")


class SaveRbdRequest(BaseModel):
    rbd: dict


@router.get("/analyses/{analysis_id}/rbd")
async def get_rbd(analysis_id: str, user: dict = Depends(verify_supabase_token)):
    """
    The RBD is a series backbone of ungrouped components + redundancy-group blocks
    (k-out-of-n, optional common-cause β). Returns the derived node plus the raw
    components + groups (with quantity and MTTF) so the diagram can render fully.
    """
    db = await get_database()
    docs = []
    async for c in db.reliability_components.find({"analysis_id": analysis_id}).sort("created_at", 1):
        if c.get("dist"):
            docs.append(c)
    dist_by_id = {str(c["_id"]): c["dist"] for c in docs}

    comps = [{
        "id": str(c["_id"]),
        "name": c.get("name", "Component"),
        "group_id": str(c["group_id"]) if c.get("group_id") else None,
        "quantity": int(c.get("quantity", 1) or 1),
        "mttf_hours": mttf_dist(c["dist"]),
    } for c in docs]

    groups = await load_groups(db, analysis_id)
    members_by_group: dict = {}
    for c in comps:
        if c.get("group_id"):
            members_by_group.setdefault(c["group_id"], []).append({"id": c["id"], "name": c["name"]})
    for g in groups:
        g["members"] = members_by_group.get(g["id"], [])
        g["n"] = len(g["members"])
        mds = [dist_by_id[m["id"]] for m in g["members"] if m["id"] in dist_by_id]
        g["mttf_hours"] = block_mttf(mds, g.get("k", 1), g.get("beta", 0.0)) if mds else None

    return {"rbd": build_rbd_from_groups(comps, groups), "components": comps,
            "groups": groups, "source": "groups"}


@router.put("/analyses/{analysis_id}/rbd")
async def save_rbd(analysis_id: str, data: SaveRbdRequest, user: dict = Depends(verify_supabase_token)):
    db = await get_database()
    a = await db.reliability_analyses.find_one({"_id": _oid(analysis_id)})
    if not a:
        raise HTTPException(status_code=404, detail="Reliability analysis not found")

    ids = set()
    async for c in db.reliability_components.find({"analysis_id": analysis_id}):
        if c.get("dist"):
            ids.add(str(c["_id"]))
    refs = _refs(data.rbd)
    unknown = refs - ids
    if unknown:
        raise HTTPException(status_code=422, detail=f"RBD references unknown components: {sorted(unknown)}")

    await db.reliability_rbd.replace_one(
        {"analysis_id": analysis_id},
        {"analysis_id": analysis_id, "rbd": data.rbd, "updated_at": datetime.now(timezone.utc)},
        upsert=True,
    )
    await trigger_reliability_update_webhook(a["project_id"], user["email"], "rbd", analysis_id)
    return {"rbd": data.rbd, "source": "stored"}
