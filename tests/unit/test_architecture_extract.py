"""
Tests for the reliability module's ONLY AI surface (app/services/architecture_extract.py).

Two halves:
  1. derive_structure / _topo_order  — fully deterministic, no fakes.
     Dedup, edge resolution, topo order, cycle/disconnect fallback, redundancy hints.
  2. extract_architecture            — HAZOP choke-point: the module-global _aclient
     is replaced with a SimpleNamespace whose messages.create returns a canned
     response. We never touch the real anthropic SDK network path.

Seam: monkeypatch.setattr("app.services.architecture_extract._aclient", fake).
The real module builds _aclient once at import from settings.ANTHROPIC_API_KEY;
patching the module global is the same seam the route tier will use.
"""

from types import SimpleNamespace

import pytest

from app.services import architecture_extract as A
from app.services.architecture_extract import (
    ExtractedComponent, ExtractedArchitecture, derive_structure, _topo_order,
    extract_architecture,
)


def _arch(*specs):
    """specs: (name, type, [connects_to...]) → ExtractedArchitecture."""
    comps = [ExtractedComponent(name=n, type=t, connects_to=list(ct)) for n, t, ct in specs]
    return ExtractedArchitecture(components=comps)


# ==========================================================================
# derive_structure — dedup
# ==========================================================================
def test_derive_dedup_case_insensitive():
    arch = _arch(("PSU", "power", []), ("psu", "power", []), ("Ctrl", "mcu", []))
    out = derive_structure(arch)
    names = [c["name"] for c in out["components"]]
    assert names == ["PSU", "Ctrl"]   # second 'psu' dropped, first casing kept


def test_derive_trims_whitespace_and_drops_blank_names():
    arch = _arch(("  PSU  ", "power", []), ("", "x", []), ("   ", "y", []))
    out = derive_structure(arch)
    assert [c["name"] for c in out["components"]] == ["PSU"]


# ==========================================================================
# derive_structure — edges
# ==========================================================================
def test_derive_edges_resolved_to_known_names():
    arch = _arch(("A", "", ["B"]), ("B", "", ["C"]), ("C", "", []))
    out = derive_structure(arch)
    assert {"from": "A", "to": "B"} in out["edges"]
    assert {"from": "B", "to": "C"} in out["edges"]
    assert len(out["edges"]) == 2


def test_derive_edges_ignore_unknown_targets():
    arch = _arch(("A", "", ["Ghost"]), ("B", "", []))
    out = derive_structure(arch)
    assert out["edges"] == []   # 'Ghost' isn't a known component


def test_derive_edges_ignore_self_loops():
    arch = _arch(("A", "", ["A"]))   # points to itself
    out = derive_structure(arch)
    assert out["edges"] == []


def test_derive_edges_target_case_insensitive():
    arch = _arch(("A", "", ["b"]), ("B", "", []))
    out = derive_structure(arch)
    assert out["edges"] == [{"from": "A", "to": "B"}]   # resolves to canonical 'B'


# ==========================================================================
# _topo_order — ordering + fallbacks
# ==========================================================================
def test_topo_order_linear_chain():
    order = _topo_order(["A", "B", "C"], [{"from": "A", "to": "B"}, {"from": "B", "to": "C"}])
    assert order == ["A", "B", "C"]


def test_topo_order_cycle_falls_back_to_input_order():
    # A->B->A is a cycle → not all nodes drain → fallback to names as-given
    names = ["A", "B"]
    edges = [{"from": "A", "to": "B"}, {"from": "B", "to": "A"}]
    assert _topo_order(names, edges) == names


def test_topo_order_disconnected_keeps_all_nodes():
    order = _topo_order(["A", "B", "C"], [{"from": "A", "to": "B"}])
    assert set(order) == {"A", "B", "C"}
    assert order.index("A") < order.index("B")


def test_topo_order_no_edges_is_input_order():
    assert _topo_order(["X", "Y", "Z"], []) == ["X", "Y", "Z"]


def test_derive_order_respects_dependencies():
    arch = _arch(("A", "", ["B"]), ("B", "", ["C"]), ("C", "", []))
    out = derive_structure(arch)
    assert out["order"] == ["A", "B", "C"]


# ==========================================================================
# derive_structure — redundancy hints
# ==========================================================================
def test_redundancy_hint_two_siblings_same_target():
    # SenA and SenB both point ONLY to Ctrl → candidate parallel pair
    arch = _arch(("SenA", "sensor", ["Ctrl"]), ("SenB", "sensor", ["Ctrl"]), ("Ctrl", "mcu", []))
    out = derive_structure(arch)
    assert out["redundancy_hints"] == [["SenA", "SenB"]]


def test_redundancy_hint_requires_single_target():
    # SenA points to two targets → not a clean redundancy hint
    arch = _arch(("SenA", "s", ["Ctrl", "Log"]), ("SenB", "s", ["Ctrl"]),
                 ("Ctrl", "", []), ("Log", "", []))
    out = derive_structure(arch)
    # only SenB has a single target; a lone source is not a hint (needs >=2)
    assert out["redundancy_hints"] == []


def test_redundancy_hint_sorted_and_deduped():
    arch = _arch(("Zed", "", ["T"]), ("Alpha", "", ["T"]), ("T", "", []))
    out = derive_structure(arch)
    assert out["redundancy_hints"] == [["Alpha", "Zed"]]   # sorted


def test_no_redundancy_hint_single_sibling():
    arch = _arch(("A", "", ["T"]), ("T", "", []))
    out = derive_structure(arch)
    assert out["redundancy_hints"] == []


# ==========================================================================
# derive_structure — empty
# ==========================================================================
def test_derive_empty_architecture():
    out = derive_structure(ExtractedArchitecture(components=[]))
    assert out == {"components": [], "edges": [], "order": [], "redundancy_hints": []}


# ==========================================================================
# extract_architecture — CHOKE POINT (faked _aclient), never real SDK
# ==========================================================================
def _tool_use_block(payload):
    return SimpleNamespace(type="tool_use", name="emit_architecture", input=payload)


def _fake_client(response_content):
    async def _create(**kwargs):
        return SimpleNamespace(content=response_content)
    return SimpleNamespace(messages=SimpleNamespace(create=_create))


@pytest.mark.asyncio
async def test_extract_happy_returns_parsed_architecture(monkeypatch):
    payload = {"components": [
        {"name": "PSU", "type": "power", "connects_to": ["Ctrl"]},
        {"name": "Ctrl", "type": "mcu", "connects_to": []},
    ]}
    monkeypatch.setattr(A, "_aclient", _fake_client([_tool_use_block(payload)]))
    result = await extract_architecture("ZmFrZQ==", "image/png")
    assert isinstance(result, ExtractedArchitecture)
    assert [c.name for c in result.components] == ["PSU", "Ctrl"]
    assert result.components[0].connects_to == ["Ctrl"]


@pytest.mark.asyncio
async def test_extract_ignores_non_tool_blocks_before_tool_use(monkeypatch):
    text_block = SimpleNamespace(type="text", text="here is the structure")
    payload = {"components": [{"name": "Solo", "type": "", "connects_to": []}]}
    monkeypatch.setattr(A, "_aclient", _fake_client([text_block, _tool_use_block(payload)]))
    result = await extract_architecture("ZmFrZQ==", "image/png")
    assert [c.name for c in result.components] == ["Solo"]


@pytest.mark.asyncio
async def test_extract_no_tool_call_raises_runtimeerror(monkeypatch):
    # model returned only text, never the emit_architecture tool call
    text_only = [SimpleNamespace(type="text", text="I can't read this")]
    monkeypatch.setattr(A, "_aclient", _fake_client(text_only))
    with pytest.raises(RuntimeError):
        await extract_architecture("ZmFrZQ==", "image/png")


@pytest.mark.asyncio
async def test_extract_wrong_tool_name_raises(monkeypatch):
    wrong = [SimpleNamespace(type="tool_use", name="something_else", input={})]
    monkeypatch.setattr(A, "_aclient", _fake_client(wrong))
    with pytest.raises(RuntimeError):
        await extract_architecture("ZmFrZQ==", "image/png")


@pytest.mark.asyncio
async def test_extract_no_client_raises_runtimeerror(monkeypatch):
    # ANTHROPIC_API_KEY unset at import → _aclient is None
    monkeypatch.setattr(A, "_aclient", None)
    with pytest.raises(RuntimeError):
        await extract_architecture("ZmFrZQ==", "image/png")