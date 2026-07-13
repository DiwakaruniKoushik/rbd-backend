"""
Extended pure-math tests for the deterministic reliability engine.

Complements (does NOT overlap) the existing test_engine.py golden vectors. Focus:
  - reliability_expression: the closed-form Σ cₖ·e^(−μₖt) must reassemble to the
    numeric system_reliability at sampled t (the headline cross-check), plus every
    early-return branch (empty / weibull member / koon-too-big).
  - system_availability: per-unit by design — quantity has NO effect (pinned
    deliberately; see test docstring — do NOT "fix" this into a bug).
  - weibull_mle direct: monotone fit, censoring, no-failure guard, boundary note.
  - apply_field_update_count: rate math, exposure/negative guards.
  - reliability_curve / system_mttf edge behavior.
  - importance_ranking degenerate q_sys→0 branch.
  - build_rbd_from_components / build_rbd_from_groups shapes & collapses.
  - block_mttf, default_series_rbd, dist helpers, eval_node error paths.

No RNG, no LLM, no DB — same input → same output.
"""

import math
import pytest

from app.services import engine as E


# --------------------------------------------------------------------------
# small reusable systems
# --------------------------------------------------------------------------
def _series(*fits):
    comps = [{"id": f"c{i}", "name": f"C{i}", "dist": E.exp_from_fit(f)} for i, f in enumerate(fits)]
    rbd = {"type": "series", "children": [{"type": "component", "ref": c["id"]} for c in comps]}
    return {"components": comps, "rbd": rbd}


def _parallel(*fits):
    comps = [{"id": f"c{i}", "name": f"C{i}", "dist": E.exp_from_fit(f)} for i, f in enumerate(fits)]
    rbd = {"type": "parallel", "children": [{"type": "component", "ref": c["id"]} for c in comps]}
    return {"components": comps, "rbd": rbd}


def _single(fit, **extra):
    c = {"id": "a", "name": "A", "dist": E.exp_from_fit(fit), **extra}
    return {"components": [c], "rbd": {"type": "component", "ref": "a"}}


# ==========================================================================
# reliability_expression — the closed form must reassemble to the numeric curve
# ==========================================================================
def _reassemble(expr, t):
    """Σ coeff · e^(−rate_fit · FIT · t) from the returned term list."""
    total = 0.0
    for term in expr["terms"]:
        total += term["coeff"] * math.exp(-term["rate_fit"] * E.FIT * t)
    return total


@pytest.mark.parametrize("system", [
    _series(120, 50, 200),
    _parallel(500, 500),
    _series(100, 200),
])
def test_reliability_expression_reassembles_to_numeric(system):
    expr = E.reliability_expression(system)
    assert expr["kind"] == "exp_sum"
    for t in (0.0, 5_000.0, 50_000.0, 500_000.0):
        assert _reassemble(expr, t) == pytest.approx(E.system_reliability(system, t), abs=1e-9)


def test_reliability_expression_koon_reassembles():
    comps = [{"id": c, "name": c, "dist": E.exp_from_fit(500)} for c in ("a", "b", "c")]
    kids = [{"type": "component", "ref": c} for c in ("a", "b", "c")]
    system = {"components": comps, "rbd": {"type": "koon", "k": 2, "children": kids}}
    expr = E.reliability_expression(system)
    assert expr["kind"] == "exp_sum"
    for t in (0.0, 1e5, 1e6):
        assert _reassemble(expr, t) == pytest.approx(E.system_reliability(system, t), abs=1e-9)


def test_reliability_expression_empty():
    assert E.reliability_expression({"components": [], "rbd": None})["kind"] == "empty"


def test_reliability_expression_weibull_member_not_exponential():
    comps = [{"id": "a", "name": "A", "dist": {"kind": "weibull", "beta": 2.0, "eta": 10000.0}}]
    system = {"components": comps, "rbd": {"type": "component", "ref": "a"}}
    out = E.reliability_expression(system)
    assert out["kind"] == "not_exponential"
    assert "Weibull" in out["reason"]


def test_reliability_expression_koon_too_big_not_exponential():
    comps = [{"id": f"c{i}", "name": f"C{i}", "dist": E.exp_from_fit(500)} for i in range(9)]
    kids = [{"type": "component", "ref": c["id"]} for c in comps]
    system = {"components": comps, "rbd": {"type": "koon", "k": 1, "children": kids}}
    out = E.reliability_expression(system)
    assert out["kind"] == "not_exponential"


def test_reliability_expression_quantity_scales_rate():
    # qty=2 in the rate_of map => the single term's rate doubles vs qty=1
    base = _single(300)
    expr1 = E.reliability_expression(base)
    q2 = _single(300, quantity=2)
    expr2 = E.reliability_expression(q2)
    assert expr2["terms"][0]["rate_fit"] == pytest.approx(2 * expr1["terms"][0]["rate_fit"], rel=1e-9)


# ==========================================================================
# system_availability — PER-UNIT BY DESIGN. quantity must NOT change it.
# This asymmetry vs system_reliability (which applies R**qty) is intentional;
# pinned here so a later refactor doesn't silently "fix" it. Do not xfail.
# ==========================================================================
def test_availability_ignores_quantity_by_design():
    s1 = _single(1000, mttr_hours=10.0)
    s3 = _single(1000, mttr_hours=10.0, quantity=3)
    assert E.system_availability(s1) == pytest.approx(E.system_availability(s3), rel=1e-12)


def test_availability_single_component_formula():
    mtbf = 1.0 / (1000 * E.FIT)
    s = _single(1000, mttr_hours=5.0)
    assert E.system_availability(s) == pytest.approx(mtbf / (mtbf + 5.0), rel=1e-12)


def test_availability_zero_mttr_is_one():
    assert E.system_availability(_single(1000, mttr_hours=0.0)) == pytest.approx(1.0, rel=1e-12)


def test_availability_parallel_exceeds_series():
    # same two units: 1oo2 availability > series availability
    comps = [{"id": "a", "name": "A", "dist": E.exp_from_fit(5000), "mttr_hours": 50.0},
             {"id": "b", "name": "B", "dist": E.exp_from_fit(5000), "mttr_hours": 50.0}]
    par = {"components": comps, "rbd": {"type": "parallel",
           "children": [{"type": "component", "ref": "a"}, {"type": "component", "ref": "b"}]}}
    ser = {"components": comps, "rbd": {"type": "series",
           "children": [{"type": "component", "ref": "a"}, {"type": "component", "ref": "b"}]}}
    assert E.system_availability(par) > E.system_availability(ser)


# ==========================================================================
# weibull_mle — direct
# ==========================================================================
def test_weibull_mle_no_failures_raises():
    with pytest.raises(ValueError):
        E.weibull_mle([{"time": 100, "censored": True}, {"time": 200, "censored": True}])


def test_weibull_mle_recovers_shape_of_wearout_data():
    # increasing-hazard data → beta > 1
    fails = [{"time": h, "censored": False} for h in
             [5200, 6100, 6800, 7300, 7700, 8100, 8700, 9200, 9500, 9900,
              10400, 11200, 12000, 12800, 13500]]
    susp = [{"time": 14600, "censored": True} for _ in range(45)]
    fit = E.weibull_mle(fails + susp)
    assert fit["beta"] > 1.15
    assert fit["n_failures"] == 15
    assert fit["n_suspensions"] == 45
    assert fit["eta"] > 0
    assert fit["mttf"] == pytest.approx(fit["eta"] * math.gamma(1 + 1 / fit["beta"]), rel=1e-9)


def test_weibull_mle_observed_lambda_uses_failures_over_exposure():
    recs = [{"time": 1000, "censored": False}, {"time": 2000, "censored": False},
            {"time": 3000, "censored": True}]
    fit = E.weibull_mle(recs)
    exposure = 1000 + 2000 + 3000
    assert fit["total_exposure_h"] == pytest.approx(exposure)
    assert fit["observed_lambda_fit"] == pytest.approx((2 / exposure) / E.FIT, rel=1e-9)


def test_weibull_mle_ignores_nonpositive_times():
    recs = [{"time": 0, "censored": False}, {"time": -5, "censored": False},
            {"time": 1000, "censored": False}, {"time": 2000, "censored": False}]
    fit = E.weibull_mle(recs)
    # only the two positive failures count
    assert fit["n_failures"] == 2


# ==========================================================================
# apply_field_update_count — rate math + guards
# ==========================================================================
def test_field_update_count_rate_math():
    s = _series(100, 200)
    out = E.apply_field_update_count(s, "c0", failures=5, units=1000, hours=2000,
                                     fleet=4800, warranty_hours=14600, cost_per_claim=1500)
    exposure = 1000 * 2000
    expected_fit = (5 / exposure) / E.FIT
    assert out["verdict"]["observed_lambda_fit"] == pytest.approx(expected_fit, rel=1e-9)
    assert out["updated_dist"]["dist"]["kind"] == "exponential"
    assert out["updated_dist"]["dist"]["lambda"] == pytest.approx(expected_fit * E.FIT, rel=1e-9)


def test_field_update_count_zero_exposure_raises():
    s = _series(100, 200)
    with pytest.raises(ValueError):
        E.apply_field_update_count(s, "c0", 1, 0, 100, 4800, 14600, 1500)


def test_field_update_count_negative_failures_raises():
    s = _series(100, 200)
    with pytest.raises(ValueError):
        E.apply_field_update_count(s, "c0", -1, 100, 100, 4800, 14600, 1500)


def test_field_update_count_zero_failures_floors_rate():
    s = _series(100, 200)
    out = E.apply_field_update_count(s, "c0", 0, 1000, 1000, 4800, 14600, 1500)
    # obs_fit==0 → engine floors dist to exp_from_fit(1e-6), so lambda>0
    assert out["updated_dist"]["dist"]["lambda"] > 0
    assert out["verdict"]["n_failures"] == 0


# ==========================================================================
# reliability_curve / system_mttf edges
# ==========================================================================
def test_reliability_curve_length_and_monotone():
    s = _series(120, 50, 200)
    curve = E.reliability_curve(s, points=50)
    assert len(curve) == 51
    assert curve[0]["t"] == 0.0 and curve[0]["r"] == pytest.approx(1.0)
    rs = [p["r"] for p in curve]
    assert all(rs[i] >= rs[i + 1] - 1e-12 for i in range(len(rs) - 1))  # non-increasing


def test_reliability_curve_explicit_horizon():
    s = _single(1000)
    curve = E.reliability_curve(s, points=10, horizon=1e6)
    assert curve[-1]["t"] == pytest.approx(1e6)


def test_system_mttf_single_exponential_matches_one_over_lambda():
    s = _single(1000)
    assert E.system_mttf(s) == pytest.approx(1.0 / (1000 * E.FIT), rel=1e-3)


def test_system_mttf_series_less_than_min_component():
    s = _series(120, 50, 200)
    mttf_min = min(1.0 / (f * E.FIT) for f in (120, 50, 200))
    assert E.system_mttf(s) < mttf_min


# ==========================================================================
# importance_ranking degenerate branch
# ==========================================================================
def test_importance_ranking_qsys_zero_gives_zero_criticality():
    # At exactly t=0 the reliability_at zero-guard makes every R(t)=1.0, so
    # r_sys=1.0 and q_sys=0.0 EXACTLY — the only way to hit the `q_sys > 0`
    # else-branch (crit=0.0). (At a tiny t>0, q_sys is ~1e-13 but strictly
    # positive, so the normal crit formula runs and returns finite values.)
    s = _series(120, 50, 200)
    out = E.importance_ranking(s, 0.0)
    assert out["r_system"] == 1.0
    assert all(row["criticality_importance"] == 0.0 for row in out["ranking"])
    # ranks still assigned 1..n
    assert sorted(r["rank"] for r in out["ranking"]) == [1, 2, 3]


def test_importance_ranking_lambda_share_sums_to_one():
    s = _series(120, 50, 200)
    out = E.importance_ranking(s, 14600)
    assert sum(r["lambda_share"] for r in out["ranking"]) == pytest.approx(1.0, rel=1e-9)


# ==========================================================================
# build_rbd_from_components — role-driven shapes
# ==========================================================================
def test_build_rbd_from_components_all_series():
    comps = [{"id": "a", "role": "series"}, {"id": "b", "role": "series"}]
    rbd = E.build_rbd_from_components(comps)
    assert rbd["type"] == "series"
    assert {c["ref"] for c in rbd["children"]} == {"a", "b"}


def test_build_rbd_from_components_parallel_block_appended():
    comps = [{"id": "a", "role": "series"},
             {"id": "b", "role": "parallel"}, {"id": "c", "role": "parallel"}]
    rbd = E.build_rbd_from_components(comps)
    assert rbd["type"] == "series"
    par = [c for c in rbd["children"] if c["type"] == "parallel"][0]
    assert {c["ref"] for c in par["children"]} == {"b", "c"}


def test_build_rbd_from_components_single_collapses():
    rbd = E.build_rbd_from_components([{"id": "a", "role": "series"}])
    assert rbd == {"type": "component", "ref": "a"}


def test_build_rbd_from_components_empty_is_none():
    assert E.build_rbd_from_components([]) is None


def test_build_rbd_from_components_all_parallel():
    comps = [{"id": "a", "role": "parallel"}, {"id": "b", "role": "parallel"}]
    rbd = E.build_rbd_from_components(comps)
    # no series-role parts → the single parallel block is the whole RBD
    assert rbd["type"] == "parallel"


# ==========================================================================
# build_rbd_from_groups — collapse & ordering
# ==========================================================================
def test_build_rbd_from_groups_single_member_degrades_to_component():
    comps = [{"id": "x", "group_id": None}, {"id": "a", "group_id": "g1"}]
    groups = [{"id": "g1", "type": "parallel", "k": 1, "beta": 0.0}]
    rbd = E.build_rbd_from_groups(comps, groups)
    # g1 has one member → becomes a bare component in series with x
    assert rbd["type"] == "series"
    assert all(c["type"] == "component" for c in rbd["children"])


def test_build_rbd_from_groups_empty_group_dropped():
    comps = [{"id": "x", "group_id": None}]
    groups = [{"id": "g_empty", "type": "parallel", "k": 1, "beta": 0.0}]
    rbd = E.build_rbd_from_groups(comps, groups)
    # only ungrouped x remains → single component
    assert rbd == {"type": "component", "ref": "x"}


def test_build_rbd_from_groups_position_orders_slots():
    comps = [{"id": "x", "group_id": None, "position": 5},
             {"id": "y", "group_id": None, "position": 1}]
    groups = []
    rbd = E.build_rbd_from_groups(comps, groups)
    assert [c["ref"] for c in rbd["children"]] == ["y", "x"]


def test_build_rbd_from_groups_none_when_empty():
    assert E.build_rbd_from_groups([], []) is None


def test_build_rbd_from_groups_koon_beta_carried():
    comps = [{"id": "a", "group_id": "g1"}, {"id": "b", "group_id": "g1"}]
    groups = [{"id": "g1", "type": "koon", "k": 2, "beta": 0.07}]
    rbd = E.build_rbd_from_groups(comps, groups)
    # two members, single group → the group node is the whole RBD
    assert rbd["type"] == "koon"
    assert rbd["k"] == 2 and rbd["beta"] == 0.07 and len(rbd["children"]) == 2


# ==========================================================================
# block_mttf / default_series_rbd / build_system
# ==========================================================================
def test_block_mttf_empty_is_none():
    assert E.block_mttf([]) is None


def test_block_mttf_1oo2_exceeds_single():
    d = E.exp_from_fit(500)
    single = E.system_mttf(_single(500))
    block = E.block_mttf([d, d], k=1, beta=0.0)
    assert block > single  # redundancy raises MTTF


def test_default_series_rbd_shape():
    rbd = E.default_series_rbd(["a", "b", "c"])
    assert rbd["type"] == "series"
    assert [c["ref"] for c in rbd["children"]] == ["a", "b", "c"]


def test_build_system_defaults_rbd_when_none():
    docs = [{"id": "a", "dist": E.exp_from_fit(100), "role": "series"},
            {"id": "b", "dist": E.exp_from_fit(200), "role": "series"}]
    system = E.build_system(docs, None)
    assert system["rbd"] is not None
    assert {c["id"] for c in system["components"]} == {"a", "b"}


def test_build_system_marks_grouped_as_redundant():
    docs = [{"id": "a", "dist": E.exp_from_fit(100), "group_id": "g1"}]
    system = E.build_system(docs, {"type": "component", "ref": "a"})
    assert system["components"][0]["redundant"] is True


# ==========================================================================
# dist helpers + eval_node error paths
# ==========================================================================
def test_reliability_at_zero_time_is_one():
    assert E.reliability_at(E.exp_from_fit(1000), 0) == 1.0
    assert E.reliability_at(E.exp_from_fit(1000), -5) == 1.0


def test_reliability_at_unknown_kind_raises():
    with pytest.raises(ValueError):
        E.reliability_at({"kind": "lognormal"}, 100)


def test_mttf_dist_weibull_uses_gamma():
    d = {"kind": "weibull", "beta": 2.0, "eta": 10000.0}
    assert E.mttf_dist(d) == pytest.approx(10000.0 * math.gamma(1.5), rel=1e-9)


def test_mttf_dist_unknown_kind_raises():
    with pytest.raises(ValueError):
        E.mttf_dist({"kind": "gamma"})


def test_eval_node_unknown_type_raises():
    with pytest.raises(ValueError):
        E.eval_node({"type": "bridge", "children": []}, {})


def test_dist_lambda_fit_roundtrip():
    assert E.dist_lambda_fit(E.exp_from_fit(750)) == pytest.approx(750, rel=1e-9)


# ==========================================================================
# solve_bundle empty guard
# ==========================================================================
def test_solve_bundle_empty_system():
    assert E.solve_bundle({"components": [], "rbd": None}, 100, 14600, 1500) == {"empty": True}


def test_solve_bundle_full_shape():
    s = _series(120, 50, 200)
    b = E.solve_bundle(s, 4800, 14600, 1500)
    assert b["empty"] is False
    for key in ("mttf_hours", "mttf_years", "availability", "system_lambda_fit",
                "reliability_curve", "reliability_expression", "reliability_milestones",
                "critical_parts", "warranty", "config"):
        assert key in b
    assert b["reliability_milestones"]["one_year"] == pytest.approx(
        E.system_reliability(s, 8760.0), rel=1e-12)