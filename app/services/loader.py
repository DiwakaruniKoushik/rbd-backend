"""Load stored components + redundancy groups for an analysis and assemble a `system`.

The RBD is a series backbone whose slots are ungrouped components or group blocks
(k-out-of-n with optional common-cause β). See engine.build_rbd_from_groups.
"""

from app.services.engine import build_system, build_rbd_from_groups


async def load_groups(db, analysis_id):
    """Return normalized group dicts (id as str) for an analysis."""
    out = []
    async for g in db.reliability_groups.find({"analysis_id": analysis_id}):
        out.append({
            "id": str(g["_id"]),
            "name": g.get("name", "Group"),
            "type": g.get("type", "parallel"),
            "k": int(g.get("k", 1) or 1),
            "beta": float(g.get("beta", 0.0) or 0.0),
            "position": g.get("position"),
        })
    return out


def _refs(node) -> set:
    if node is None:
        return set()
    if node.get("type") == "component":
        return {node["ref"]}
    out = set()
    for c in node.get("children", []):
        out |= _refs(c)
    return out


async def build_system_for_analysis(db, analysis_id: str):
    """
    Returns (system_or_None, meta).
    system is None when there are no usable (rate-complete) components.
    meta: {total, usable, incomplete, rbd_source}.
    """
    docs = [c async for c in db.reliability_components.find({"analysis_id": analysis_id})]
    total = len(docs)
    usable = []
    for c in docs:
        if c.get("dist"):
            usable.append({
                "id": str(c["_id"]),
                "name": c.get("name", "Component"),
                "dist": c["dist"],
                "mttr_hours": float(c.get("mttr_hours", 0.0) or 0.0),
                "quantity": int(c.get("quantity", 1) or 1),
                "group_id": str(c["group_id"]) if c.get("group_id") else None,
                "position": c.get("position"),
            })
    incomplete = total - len(usable)
    if not usable:
        return None, {"total": total, "usable": 0, "incomplete": incomplete, "rbd_source": "none"}

    groups = await load_groups(db, analysis_id)
    rbd = build_rbd_from_groups(usable, groups)
    system = build_system(usable, rbd)
    return system, {"total": total, "usable": len(usable), "incomplete": incomplete,
                    "groups": len(groups), "rbd_source": "groups"}
