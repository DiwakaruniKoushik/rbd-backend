"""
AI first-pass extraction of a component architecture from an uploaded diagram image.

The ONLY AI in the reliability module, and it never touches the numbers: a single
vision call proposes a component list + how the blocks connect. The user then reviews
the list, fills in failure rates, and confirms redundancy before anything is computed.
Everything downstream stays deterministic.

Adapted from the FTA backend's architecture_extract (forced tool-use vision call).
"""

from typing import List, Optional

import anthropic
from pydantic import BaseModel, Field

from app.config import settings

_aclient = (
    anthropic.AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    if settings.ANTHROPIC_API_KEY
    else None
)


class ExtractedComponent(BaseModel):
    name: str = ""
    type: str = ""                                    # free-text category hint (e.g. "power supply")
    connects_to: List[str] = Field(default_factory=list)  # downstream component NAMES


class ExtractedArchitecture(BaseModel):
    components: List[ExtractedComponent] = Field(default_factory=list)


_EXTRACT_TOOL = {
    "name": "emit_architecture",
    "description": "Return the components and how they connect, read from the diagram.",
    "input_schema": ExtractedArchitecture.model_json_schema(),
}

SYSTEM_PROMPT = """You read a system-architecture / block diagram for an automotive, machinery, or
railway system and extract its structure for a reliability (RBD) tool.

For EVERY block/box in the diagram return:
- name: the box label, verbatim and unique. If two boxes share a label, disambiguate (e.g. "Sensor A", "Sensor B").
- type: a short lowercase category for the part (e.g. "power supply", "microcontroller", "sensor",
  "relay", "connector", "motor driver"). Use "" if unclear.
- connects_to: the names of the downstream box(es) this box's output arrow points to.

Rules:
- Only use box names you actually emit in the components list.
- Follow the arrows/wires to determine connects_to; a box with no outgoing arrow has an empty list.
- Do NOT invent failure rates, probabilities, or hazards — only the structure that is visibly drawn.
- Always call the emit_architecture tool."""


async def extract_architecture(image_b64: str, media_type: str) -> ExtractedArchitecture:
    """One vision call → the structured architecture (forced tool-use)."""
    if _aclient is None:
        raise RuntimeError("ANTHROPIC_API_KEY not configured on the reliability backend")
    resp = await _aclient.messages.create(
        model=settings.RELIABILITY_LLM_MODEL,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        tools=[_EXTRACT_TOOL],
        tool_choice={"type": "tool", "name": "emit_architecture"},
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_b64}},
                    {"type": "text", "text": "Extract the architecture (components + connections)."},
                ],
            }
        ],
    )
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and block.name == "emit_architecture":
            return ExtractedArchitecture.model_validate(block.input)
    raise RuntimeError("The vision model did not return the emit_architecture tool call")


# --------------------------------------------------------------------------
# Deterministic post-processing: order (series backbone) + redundancy hints
# --------------------------------------------------------------------------
def derive_structure(extracted: ExtractedArchitecture) -> dict:
    """
    From the extracted components + connections, deterministically derive:
      - a de-duplicated component list (name, type)
      - edges (from -> to) resolved to known names
      - a suggested SERIES order (topological sort; falls back to extraction order)
      - redundancy hints: sets of siblings that share the same downstream target (candidate
        parallel blocks the user should confirm)
    """
    comps = []
    seen = set()
    for c in extracted.components:
        nm = (c.name or "").strip()
        if nm and nm.lower() not in seen:
            seen.add(nm.lower())
            comps.append({"name": nm, "type": (c.type or "").strip()})
    names = {c["name"].lower(): c["name"] for c in comps}

    edges = []
    for c in extracted.components:
        src = (c.name or "").strip()
        if src.lower() not in names:
            continue
        for t in c.connects_to:
            tl = (t or "").strip().lower()
            if tl in names and tl != src.lower():
                edges.append({"from": names[src.lower()], "to": names[tl]})

    order = _topo_order([c["name"] for c in comps], edges)

    # redundancy hint: components that point to exactly the same single downstream target
    downstream = {}
    for e in edges:
        downstream.setdefault(e["from"], set()).add(e["to"])
    by_target = {}
    for src, tgts in downstream.items():
        if len(tgts) == 1:
            by_target.setdefault(next(iter(tgts)), []).append(src)
    redundancy_hints = [sorted(srcs) for srcs in by_target.values() if len(srcs) >= 2]

    return {"components": comps, "edges": edges, "order": order, "redundancy_hints": redundancy_hints}


def _topo_order(names: List[str], edges: List[dict]) -> List[str]:
    """Kahn topological sort; falls back to input order on a cycle/disconnect."""
    from collections import defaultdict, deque
    indeg = {n: 0 for n in names}
    adj = defaultdict(list)
    for e in edges:
        if e["from"] in indeg and e["to"] in indeg:
            adj[e["from"]].append(e["to"])
            indeg[e["to"]] += 1
    q = deque([n for n in names if indeg[n] == 0])
    out = []
    while q:
        n = q.popleft()
        out.append(n)
        for m in adj[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                q.append(m)
    return out if len(out) == len(names) else names
