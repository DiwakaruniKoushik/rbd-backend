"""
Golden-vector + property tests for the deterministic reliability engine.

These pin the numbers the customer sees. Run from the backend root:
    venv\\Scripts\\python -m pytest -q
"""

import math
import pytest

from app.services import engine as E


def dcu():
    """The Train Door Control Unit reference system."""
    comps = [
        {"id": "psu", "name": "Power Supply", "dist": E.exp_from_fit(120), "mttr_hours": 4},
        {"id": "mcu", "name": "Microcontroller", "dist": E.exp_from_fit(50), "mttr_hours": 2},
        {"id": "drv", "name": "Motor Driver", "dist": E.exp_from_fit(200), "mttr_hours": 6},
        {"id": "rly", "name": "Relay", "dist": E.exp_from_fit(60), "mttr_hours": 3},
        {"id": "con", "name": "Connector", "dist": E.exp_from_fit(40), "mttr_hours": 2},
        {"id": "sa", "name": "Sensor A", "dist": E.exp_from_fit(80), "mttr_hours": 2, "redundant": True},
        {"id": "sb", "name": "Sensor B", "dist": E.exp_from_fit(80), "mttr_hours": 2, "redundant": True},
    ]
    rbd = {"type": "series", "children": [
        {"type": "component", "ref": "psu"}, {"type": "component", "ref": "mcu"},
        {"type": "component", "ref": "drv"}, {"type": "component", "ref": "rly"},
        {"type": "component", "ref": "con"},
        {"type": "parallel", "children": [{"type": "component", "ref": "sa"}, {"type": "component", "ref": "sb"}]},
    ]}
    return {"components": comps, "rbd": rbd}


WARRANTY_HOURS = 2 * 365 * 20  # 14600


def test_dcu_mttf():
    assert E.system_mttf(dcu()) == pytest.approx(2_049_089, rel=1e-3)


def test_dcu_availability():
    assert E.system_availability(dcu()) == pytest.approx(0.9999980, abs=1e-6)


def test_dcu_warranty():
    w = E.warranty_forecast(dcu(), 4800, WARRANTY_HOURS, 1500)
    assert w["expected_returns"] == pytest.approx(32.8, rel=0.02)
    assert w["expected_cost"] == pytest.approx(49247, rel=0.02)


def test_dcu_critical_parts():
    r = E.importance_ranking(dcu(), WARRANTY_HOURS)
    top = r["ranking"][0]
    assert top["id"] == "drv"
    assert top["criticality_importance"] == pytest.approx(0.4246, rel=0.02)
    # redundant sensors must rank near-zero despite an 80-FIT rate
    sensors = [row for row in r["ranking"] if row["id"] in ("sa", "sb")]
    assert all(s["criticality_importance"] < 0.01 for s in sensors)


def test_weibull_refit_reveals_wearout():
    field = ([{"time": h, "censored": False} for h in
              [5200, 6100, 6800, 7300, 7700, 8100, 8700, 9200, 9500, 9900, 10400, 11200, 12000, 12800, 13500]]
             + [{"time": 14600, "censored": True} for _ in range(45)])
    out = E.apply_field_update(dcu(), "drv", field, 4800, WARRANTY_HOURS, 1500)
    v = out["verdict"]
    assert v["fitted_beta"] == pytest.approx(2.21, rel=0.05)
    assert v["wearout"] is True
    assert v["bad_actor"] is True
    assert v["obs_over_pred_ratio"] == pytest.approx(94, rel=0.1)
    assert out["after"]["mttf_hours"] < out["before"]["mttf_hours"]
    assert out["after"]["warranty"]["expected_returns"] > out["before"]["warranty"]["expected_returns"]


# ---- property / invariant tests ----
def test_series_reliability_le_min_component():
    s = dcu()
    t = 100_000
    rmap = E._rmap(s, t)
    rs = E.system_reliability(s, t)
    assert rs <= min(rmap.values()) + 1e-12


def test_redundancy_increases_mttf():
    s = dcu()
    # collapse the 1oo2 sensors into a single series sensor -> MTTF must drop
    s2 = {"components": [c for c in s["components"] if c["id"] != "sb"],
          "rbd": {"type": "series", "children": [
              {"type": "component", "ref": "psu"}, {"type": "component", "ref": "mcu"},
              {"type": "component", "ref": "drv"}, {"type": "component", "ref": "rly"},
              {"type": "component", "ref": "con"}, {"type": "component", "ref": "sa"}]}}
    assert E.system_mttf(s) > E.system_mttf(s2)


def test_pure_exponential_mttf_matches_closed_form():
    s = {"components": [{"id": "a", "name": "A", "dist": E.exp_from_fit(1000)}],
         "rbd": {"type": "component", "ref": "a"}}
    assert E.system_mttf(s) == pytest.approx(1.0 / (1000 * E.FIT), rel=1e-3)


def test_koon_matches_parallel_for_1oo2():
    s_par = {"components": [{"id": "a", "name": "A", "dist": E.exp_from_fit(500)},
                            {"id": "b", "name": "B", "dist": E.exp_from_fit(500)}],
             "rbd": {"type": "parallel", "children": [{"type": "component", "ref": "a"}, {"type": "component", "ref": "b"}]}}
    s_koon = {"components": s_par["components"],
              "rbd": {"type": "koon", "k": 1, "children": [{"type": "component", "ref": "a"}, {"type": "component", "ref": "b"}]}}
    assert E.system_reliability(s_par, 1e6) == pytest.approx(E.system_reliability(s_koon, 1e6), rel=1e-9)


def test_determinism_hash_stable():
    s = dcu()
    h1 = E.deterministic_hash({"system": s, "cfg": {"fleet": 4800}})
    h2 = E.deterministic_hash({"system": s, "cfg": {"fleet": 4800}})
    assert h1 == h2


# ---- redundancy groups: k-out-of-n + common-cause (beta) ----
def _pair(fit, beta, k=1):
    return {
        "components": [
            {"id": "a", "name": "A", "dist": E.exp_from_fit(fit)},
            {"id": "b", "name": "B", "dist": E.exp_from_fit(fit)},
        ],
        "rbd": {"type": "koon", "k": k, "beta": beta,
                "children": [{"type": "component", "ref": "a"}, {"type": "component", "ref": "b"}]},
    }


def test_ccf_beta_zero_equals_plain_koon():
    assert E.system_reliability(_pair(500, 0.0), 1e6) == pytest.approx(
        E.system_reliability(_pair(500, 0.0, k=1), 1e6), rel=1e-12)


def test_ccf_reduces_reliability_and_mttf():
    r0 = E.system_reliability(_pair(500, 0.0), 2e6)
    rb = E.system_reliability(_pair(500, 0.1), 2e6)
    assert rb < r0
    assert E.system_mttf(_pair(500, 0.1)) < E.system_mttf(_pair(500, 0.0))


def test_ccf_matches_closed_form_beta_factor():
    # 1oo2 identical exponential: R = (2e^-(1-b)λt − e^-2(1-b)λt)·e^-bλt
    lam, b, t = 500 * E.FIT, 0.1, 2e6
    exact = (2 * math.exp(-(1 - b) * lam * t) - math.exp(-2 * (1 - b) * lam * t)) * math.exp(-b * lam * t)
    assert E.system_reliability(_pair(500, b), t) == pytest.approx(exact, abs=1e-9)


def test_2oo3_between_series_and_parallel():
    comps = [{"id": c, "name": c, "dist": E.exp_from_fit(1000)} for c in ("a", "b", "c")]
    kids = [{"type": "component", "ref": c} for c in ("a", "b", "c")]
    r_1oo3 = E.system_reliability({"components": comps, "rbd": {"type": "koon", "k": 1, "children": kids}}, 5e5)
    r_2oo3 = E.system_reliability({"components": comps, "rbd": {"type": "koon", "k": 2, "children": kids}}, 5e5)
    r_3oo3 = E.system_reliability({"components": comps, "rbd": {"type": "koon", "k": 3, "children": kids}}, 5e5)
    assert r_3oo3 < r_2oo3 < r_1oo3  # more required-to-work -> less reliable


def test_build_rbd_from_groups_shape():
    comps = [{"id": "x", "group_id": None}, {"id": "a", "group_id": "g1"}, {"id": "b", "group_id": "g1"}]
    groups = [{"id": "g1", "type": "parallel", "k": 1, "beta": 0.05}]
    rbd = E.build_rbd_from_groups(comps, groups)
    assert rbd["type"] == "series"
    grp = [c for c in rbd["children"] if c["type"] == "koon"][0]
    assert grp["k"] == 1 and grp["beta"] == 0.05 and len(grp["children"]) == 2
