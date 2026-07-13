"""
Targeted coverage closers for cheap, genuine gaps found in the --cov run:
  - engine.reliability_expression: the human-readable `text` string + truncation
    branch (existing tests assert the numeric `terms` but never the formatting).
  - bom_parser: the non-numeric `beta` -> None except-branch.

Pure (no DB). Keeps these out of the .coveragerc floor by actually covering them.
"""

import io
import pytest
from openpyxl import Workbook

from app.services import engine as E
from app.services import bom_parser as B


# ==========================================================================
# reliability_expression — text + truncation formatting (engine 538-553)
# ==========================================================================
def test_expression_text_is_human_readable():
    s = {"components": [{"id": f"c{i}", "name": f"C{i}", "dist": E.exp_from_fit(f)}
                        for i, f in enumerate((120, 50, 200))],
         "rbd": {"type": "series", "children": [{"type": "component", "ref": f"c{i}"} for i in range(3)]}}
    expr = E.reliability_expression(s)
    assert expr["kind"] == "exp_sum"
    assert expr["text"].startswith("R(t) =")
    assert "FIT" in expr["text"]        # rates rendered in FIT
    assert expr["truncated"] is False


def test_expression_truncation_branch():
    # a parallel pair expands to multiple terms; max_terms=1 forces truncation
    s = {"components": [{"id": "a", "name": "A", "dist": E.exp_from_fit(500)},
                        {"id": "b", "name": "B", "dist": E.exp_from_fit(500)}],
         "rbd": {"type": "parallel",
                 "children": [{"type": "component", "ref": "a"}, {"type": "component", "ref": "b"}]}}
    expr = E.reliability_expression(s, max_terms=1)
    assert expr["truncated"] is True
    assert expr["text"].endswith("…")
    assert len(expr["terms"]) == 1       # only max_terms shown


def test_expression_single_component_coeff_one_no_multiplier():
    # coeff == 1 → the "coef" prefix is empty (mag==1 branch)
    s = {"components": [{"id": "a", "name": "A", "dist": E.exp_from_fit(300)}],
         "rbd": {"type": "component", "ref": "a"}}
    expr = E.reliability_expression(s)
    # single exponential: R(t) = e^(−… FIT·t), coefficient 1 not printed as "1·"
    assert "1·e" not in expr["text"]


def test_expression_koon_beta_closed_form_matches_numeric():
    # A koon block with common-cause beta>0 exercises the closed-form beta-factor
    # term in _rate_poly (the e^(−β·H̄) multiplier). The symbolic expansion must
    # still reassemble to the numeric system_reliability — and the β rescales the
    # pair rate (β=0.1 → the −1000 FIT term becomes −950 FIT).
    import math
    comps = [{"id": "a", "name": "A", "dist": E.exp_from_fit(500)},
             {"id": "b", "name": "B", "dist": E.exp_from_fit(500)}]
    system = {"components": comps,
              "rbd": {"type": "koon", "k": 1, "beta": 0.1,
                      "children": [{"type": "component", "ref": "a"},
                                   {"type": "component", "ref": "b"}]}}
    expr = E.reliability_expression(system)
    assert expr["kind"] == "exp_sum"
    # reassemble Σ cₖ·e^(−rateₖ·FIT·t) and compare to the numeric curve
    def _reass(t):
        return sum(tm["coeff"] * math.exp(-tm["rate_fit"] * E.FIT * t) for tm in expr["terms"])
    for t in (0.0, 1e5, 1e6):
        assert _reass(t) == pytest.approx(E.system_reliability(system, t), abs=1e-9)
    # the common-cause factor shifts the second term's rate below the β=0 value (1000)
    rates = sorted(tm["rate_fit"] for tm in expr["terms"])
    assert rates[-1] < 1000.0


# ==========================================================================
# bom_parser — non-numeric beta -> None (bom_parser 204-205)
# ==========================================================================
def _wb(rows, sheet="BOM"):
    wb = Workbook()
    ws = wb.active
    ws.title = sheet
    for r in rows:
        ws.append(r)
    bio = io.BytesIO()
    wb.save(bio)
    return bio.getvalue()


def test_beta_non_numeric_becomes_none():
    rows = [["Part Number", "FIT", "Beta"], ["P-1", 100, "notanumber"]]
    comps, errors = B.extract_components(
        _wb(rows), "BOM", 0,
        {"part_number": "Part Number", "beta": "Beta"},
        {"mode": "bom_column", "unit": "FIT", "column": "FIT"})
    assert errors == []               # a bad beta is NOT a fatal error
    assert comps[0]["beta"] is None   # it silently degrades to None


def test_detect_header_row_no_qualifying_row_returns_zero():
    # every row has < 2 non-empty cells → _detect_header_row falls back to 0
    rows = [["only"], [None], [""]]
    assert B._detect_header_row(rows) == 0