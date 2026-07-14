"""
Reliability Analysis — deterministic core engine (pure Python, no external math deps).

Ported and hardened from the verified prototype (reliability-demo). Covers the five asks:
  [1] RBD          -> eval_node / system_reliability
  [2] MTTF / R(t)  -> system_mttf / reliability_curve / system_availability
  [3] Critical parts -> importance_ranking (Birnbaum + criticality importance)
  [4] Warranty     -> warranty_forecast
  [5] In-field updates -> weibull_mle + apply_field_update (re-fit on {failures ∪ survivors})

Everything here is closed-form or fixed-tolerance numeric: same input -> same output.
No RNG, no LLM. See reliability-analysis-research/00-SYNTHESIS.md for provenance.

A "system" is a plain dict:
  {"components": [{"id","name","dist","mttr_hours","redundant","quantity"}...],
   "rbd": <node>}
A "node" is one of:
  {"type":"component","ref": <component_id>}
  {"type":"series","children":[...]}
  {"type":"parallel","children":[...]}          # active 1-of-n redundancy
  {"type":"koon","k":int,"children":[...]}       # k-out-of-n
A "dist" is {"kind":"exponential","lambda": <per-hour>} or
            {"kind":"weibull","beta":b,"eta":eta}.
"""

import math
import hashlib
import json
from itertools import combinations
from copy import deepcopy

FIT = 1e-9  # 1 FIT = 1 failure / 1e9 h  ->  lambda_per_h = fit_value * 1e-9


# --------------------------------------------------------------------------
# Distributions
# --------------------------------------------------------------------------
def reliability_at(dist, t):
    """R(t) for a single component distribution."""
    if t <= 0:
        return 1.0
    kind = dist["kind"]
    if kind == "exponential":
        return math.exp(-dist["lambda"] * t)
    if kind == "weibull":
        return math.exp(-((t / dist["eta"]) ** dist["beta"]))
    raise ValueError(f"unknown dist kind: {kind}")


def mttf_dist(dist):
    """Mean time to failure of a single distribution (hours)."""
    kind = dist["kind"]
    if kind == "exponential":
        return 1.0 / dist["lambda"]
    if kind == "weibull":
        return dist["eta"] * math.gamma(1.0 + 1.0 / dist["beta"])
    raise ValueError(kind)


def dist_lambda_fit(dist):
    """Representative failure rate in FIT (uses 1/MTTF as an equivalent constant rate)."""
    return (1.0 / mttf_dist(dist)) / FIT


def exp_from_fit(fit_value):
    """Build an exponential dist from a FIT value."""
    return {"kind": "exponential", "lambda": float(fit_value) * FIT}


# --------------------------------------------------------------------------
# RBD structure function  (deterministic solver; exposes evaluate(p_vector))
# --------------------------------------------------------------------------
def _koon(k, values):
    """Exact k-out-of-n survival probability from child survival values."""
    n = len(values)
    total = 0.0
    for size in range(k, n + 1):
        for combo in combinations(range(n), size):
            term = 1.0
            for i in range(n):
                term *= values[i] if i in combo else (1.0 - values[i])
            total += term
    return total


def eval_node(node, rmap):
    """
    Evaluate an RBD node given a map component_id -> survival value (reliability
    OR availability — the algebra is identical).

    A `koon` node may carry a common-cause factor `beta` (0..1). We model it with
    the standard beta-factor split: each member's cumulative hazard divides into an
    independent portion (1-beta) that feeds the k-of-n block, plus a shared portion
    (beta) that acts as ONE common-cause element in series with the whole group.
      R_group = koon(k, {Rᵢ^(1-β)}) · exp(-β · mean(-ln Rᵢ))
    Exact for exponential members; a principled hazard-scaling generalization for
    Weibull. beta=0 collapses to a plain k-of-n block.
    """
    ntype = node["type"]
    if ntype == "component":
        return rmap[node["ref"]]
    kids = [eval_node(c, rmap) for c in node["children"]]
    if ntype == "series":
        p = 1.0
        for r in kids:
            p *= r
        return p
    if ntype == "parallel":
        p = 1.0
        for r in kids:
            p *= (1.0 - r)
        return 1.0 - p
    if ntype == "koon":
        n = len(kids)
        k = max(1, min(int(node.get("k", 1)), n))
        beta = float(node.get("beta", 0.0) or 0.0)
        if beta > 0.0 and n >= 2:
            clamped = [max(min(r, 1.0), 0.0) for r in kids]
            independent = [r ** (1.0 - beta) for r in clamped]
            block = _koon(k, independent)
            h_bar = sum((-math.log(r) if r > 1e-300 else 700.0) for r in clamped) / n
            return block * math.exp(-beta * h_bar)
        return _koon(k, kids)
    raise ValueError(f"unknown node type: {ntype}")


def _component_map(components):
    return {c["id"]: c for c in components}


def _rmap(system, t):
    """component_id -> reliability at t, raised to component quantity (identical units in series)."""
    out = {}
    for c in system["components"]:
        r = reliability_at(c["dist"], t)
        qty = int(c.get("quantity", 1) or 1)
        out[c["id"]] = r ** qty if qty > 1 else r
    return out


def system_reliability(system, t):
    return eval_node(system["rbd"], _rmap(system, t))


def default_series_rbd(component_ids):
    """A plain series RBD over all components — the default before a user edits structure."""
    return {"type": "series", "children": [{"type": "component", "ref": cid} for cid in component_ids]}


def build_rbd_from_components(components):
    """
    Derive the RBD from each component's `role` ("series" | "parallel").
    Series-role parts form the main chain; all parallel-role parts are grouped into
    one active-redundancy (1-of-n) block placed in that chain. This keeps the diagram
    always consistent with the components table (edit a role -> the RBD updates).
    """
    series_children, parallel = [], []
    for c in components:
        node = {"type": "component", "ref": c["id"]}
        (parallel if c.get("role") == "parallel" else series_children).append(node)
    if parallel:
        series_children.append({"type": "parallel", "children": parallel})
    if not series_children:
        return None
    if len(series_children) == 1:
        return series_children[0]
    return {"type": "series", "children": series_children}


def build_rbd_from_groups(components, groups):
    """
    Build the RBD from redundancy GROUPS (Path A): a series backbone whose slots are
    either an ungrouped component or a group block (k-out-of-n, optional common-cause β).

    components: [{id, group_id?, position?}...]
    groups:     [{id, type("parallel"|"koon"), k, beta, position?, name}...]
    Members are resolved by component.group_id (single source of truth). A group with
    one surviving member degrades to that component in series; empty groups are dropped.
    """
    gmap = {g["id"]: g for g in groups}
    members = {}
    for c in components:
        gid = c.get("group_id")
        if gid and gid in gmap:
            members.setdefault(gid, []).append(c)

    def _pos(v, fallback):
        return fallback if v is None else v

    slots = []  # (position, node)
    for i, c in enumerate(components):
        gid = c.get("group_id")
        if not (gid and gid in gmap):
            slots.append((_pos(c.get("position"), i), {"type": "component", "ref": c["id"]}))
    for g in groups:
        mem = members.get(g["id"], [])
        if not mem:
            continue
        child_nodes = [{"type": "component", "ref": c["id"]} for c in mem]
        if len(mem) == 1:
            node = child_nodes[0]
        else:
            k = max(1, min(int(g.get("k", 1) or 1), len(mem)))
            node = {"type": "koon", "k": k, "beta": float(g.get("beta", 0.0) or 0.0),
                    "children": child_nodes}
        slots.append((_pos(g.get("position"), 10_000), node))

    slots.sort(key=lambda x: x[0])
    nodes = [n for _, n in slots]
    if not nodes:
        return None
    if len(nodes) == 1:
        return nodes[0]
    return {"type": "series", "children": nodes}


# --------------------------------------------------------------------------
# [2] MTTF, reliability curve, availability
# --------------------------------------------------------------------------
def _rough_system_lambda(system):
    """Sum of component failure rates (x quantity) — upper bound on the true system rate."""
    tot = 0.0
    for c in system["components"]:
        qty = int(c.get("quantity", 1) or 1)
        tot += qty / mttf_dist(c["dist"])
    return tot


def system_mttf(system):
    """MTTF = integral of R(t) dt, adaptive trapezoid until R is negligible."""
    lam = _rough_system_lambda(system)
    if lam <= 0:
        return float("inf")
    step = (1.0 / lam) / 60.0
    max_t = (1.0 / lam) * 60.0
    t, prev, total = 0.0, 1.0, 0.0
    while t < max_t:
        t2 = t + step
        cur = system_reliability(system, t2)
        total += (prev + cur) * 0.5 * step
        prev, t = cur, t2
        if cur < 1e-7:
            break
    return total


def reliability_curve(system, points=140, horizon=None):
    """Sample R(t). Horizon defaults to ~3/system-rate (R falls to ~0.05)."""
    if horizon is None:
        lam = _rough_system_lambda(system)
        horizon = (3.0 / lam) if lam > 0 else 1e6
    return [
        {"t": horizon * i / points, "r": system_reliability(system, horizon * i / points)}
        for i in range(points + 1)
    ]


def system_availability(system):
    """Steady-state availability: A_i = MTBF/(MTBF+MTTR), combined by the same RBD algebra."""
    amap = {}
    for c in system["components"]:
        mtbf = mttf_dist(c["dist"])
        mttr = float(c.get("mttr_hours", 0.0) or 0.0)
        amap[c["id"]] = mtbf / (mtbf + mttr) if (mtbf + mttr) > 0 else 1.0
    return eval_node(system["rbd"], amap)


# --------------------------------------------------------------------------
# [3] Critical parts — importance measures (structure-aware)
# --------------------------------------------------------------------------
def importance_ranking(system, mission_t):
    """Birnbaum + criticality importance at a mission time, plus failure-rate share."""
    rmap = _rmap(system, mission_t)
    r_sys = eval_node(system["rbd"], rmap)
    q_sys = 1.0 - r_sys
    eps = 1e-7
    lam_total = sum(
        int(c.get("quantity", 1) or 1) * dist_lambda_fit(c["dist"]) for c in system["components"]
    ) or 1.0

    rows = []
    for c in system["components"]:
        cid = c["id"]
        r0 = rmap[cid]
        up = dict(rmap); up[cid] = min(1.0, r0 + eps)
        dn = dict(rmap); dn[cid] = max(0.0, r0 - eps)
        birnbaum = (eval_node(system["rbd"], up) - eval_node(system["rbd"], dn)) / max(up[cid] - dn[cid], 1e-12)
        q_i = 1.0 - r0
        crit = birnbaum * q_i / q_sys if q_sys > 0 else 0.0
        qty = int(c.get("quantity", 1) or 1)
        rows.append({
            "id": cid,
            "name": c["name"],
            "lambda_fit": dist_lambda_fit(c["dist"]),
            "lambda_share": qty * dist_lambda_fit(c["dist"]) / lam_total,
            "birnbaum": birnbaum,
            "criticality_importance": crit,
            "redundant": bool(c.get("redundant", False)),
        })
    rows.sort(key=lambda x: x["criticality_importance"], reverse=True)
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    return {"mission_t": mission_t, "r_system": r_sys, "ranking": rows}


# --------------------------------------------------------------------------
# [4] Warranty forecast
# --------------------------------------------------------------------------
def warranty_forecast(system, fleet, warranty_hours, cost_per_claim, curve_points=60):
    f_expiry = 1.0 - system_reliability(system, warranty_hours)
    returns = fleet * f_expiry
    curve = [
        {"t": warranty_hours * i / curve_points,
         "cum_returns": fleet * (1.0 - system_reliability(system, warranty_hours * i / curve_points))}
        for i in range(curve_points + 1)
    ]
    return {
        "fleet": fleet,
        "warranty_hours": warranty_hours,
        "reliability_at_expiry": 1.0 - f_expiry,
        "unreliability_at_expiry": f_expiry,
        "expected_returns": returns,
        "cost_per_claim": cost_per_claim,
        "expected_cost": returns * cost_per_claim,
        "returns_curve": curve,
    }


# --------------------------------------------------------------------------
# [5] In-field updates — Weibull MLE (right-censored) + apply update
# --------------------------------------------------------------------------
def weibull_mle(records):
    """
    Fit a 2-parameter Weibull by MLE with right-censoring.
    records: [{"time": float, "censored": bool}]  (censored=True -> suspension/survivor)
    Reduces to a 1-D root-find in beta (standard censored-Weibull MLE), solved by bisection.
    Deterministic: fixed tolerance, unique maximum.
    """
    times = [float(r["time"]) for r in records if float(r["time"]) > 0]
    fails = [float(r["time"]) for r in records if (not r.get("censored")) and float(r["time"]) > 0]
    r = len(fails)
    if r == 0:
        raise ValueError("need at least one failure to fit a distribution")
    sum_ln_fail = sum(math.log(t) for t in fails)

    def g(beta):
        tb = [t ** beta for t in times]
        s_tb = sum(tb)
        s_tb_ln = sum(tb[i] * math.log(times[i]) for i in range(len(times)))
        return 1.0 / beta + sum_ln_fail / r - s_tb_ln / s_tb

    lo, hi = 0.05, 12.0
    glo = g(lo)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        gm = g(mid)
        if abs(gm) < 1e-10 or (hi - lo) < 1e-9:
            break
        if (glo > 0) != (gm > 0):
            hi = mid
        else:
            lo, glo = mid, gm
    beta = 0.5 * (lo + hi)
    eta = (sum(t ** beta for t in times) / r) ** (1.0 / beta)

    total_exposure = sum(times)
    return {
        "kind": "weibull", "beta": beta, "eta": eta,
        "n_failures": r, "n_suspensions": len(times) - r,
        "total_exposure_h": total_exposure,
        "observed_lambda_fit": (r / total_exposure) / FIT,
        "mttf": eta * math.gamma(1.0 + 1.0 / beta),
    }


def _field_update_core(system, component_id, new_dist, fit_meta, fleet, warranty_hours, cost_per_claim, mission_t):
    """Shared before/after recompute for a component whose dist is replaced by field evidence."""
    if mission_t is None:
        mission_t = warranty_hours

    def snapshot(sys):
        return {
            "mttf_hours": system_mttf(sys),
            "warranty": warranty_forecast(sys, fleet, warranty_hours, cost_per_claim),
            "critical": importance_ranking(sys, mission_t),
            "curve": reliability_curve(sys),
        }

    before = snapshot(system)
    comp = next(c for c in system["components"] if c["id"] == component_id)
    predicted_lambda_fit = dist_lambda_fit(comp["dist"])

    updated = deepcopy(system)
    next(c for c in updated["components"] if c["id"] == component_id)["dist"] = new_dist
    after = snapshot(updated)

    observed = fit_meta.get("observed_lambda_fit")
    ratio = (observed / predicted_lambda_fit) if (observed and predicted_lambda_fit) else float("inf")
    verdict = {
        "component_id": component_id,
        "component_name": comp["name"],
        "predicted_lambda_fit": predicted_lambda_fit,
        "observed_lambda_fit": observed,
        "obs_over_pred_ratio": ratio,
        "fitted_beta": fit_meta.get("beta"),
        "fitted_eta": fit_meta.get("eta"),
        "wearout": bool(fit_meta.get("beta") and fit_meta["beta"] > 1.15),
        "bad_actor": ratio > 1.5,
        "n_failures": fit_meta.get("n_failures"),
        "n_suspensions": fit_meta.get("n_suspensions"),
    }
    return {"before": before, "after": after, "fit": fit_meta, "verdict": verdict,
            "updated_dist": {"component_id": component_id, "dist": new_dist}}


def apply_field_update(system, component_id, records, fleet, warranty_hours, cost_per_claim, mission_t=None):
    """Life-data mode: re-fit a Weibull from {failures ∪ suspensions}, then recompute."""
    fit = weibull_mle(records)
    new_dist = {"kind": "weibull", "beta": fit["beta"], "eta": fit["eta"]}
    return _field_update_core(system, component_id, new_dist, fit, fleet, warranty_hours, cost_per_claim, mission_t)


def apply_field_update_count(system, component_id, failures, units, hours, fleet, warranty_hours, cost_per_claim, mission_t=None):
    """
    Count mode: observed failure rate = failures / (units * operating_hours).
    Updates the component to an exponential dist at that rate, then recomputes.
    Deterministic, no synthetic data — a plain frequentist field-rate update.
    """
    exposure = float(units) * float(hours)
    if exposure <= 0:
        raise ValueError("units and operating hours must be positive")
    if failures < 0:
        raise ValueError("failures cannot be negative")
    obs_fit = (failures / exposure) / FIT
    new_dist = exp_from_fit(obs_fit) if obs_fit > 0 else exp_from_fit(1e-6)
    fit_meta = {
        "kind": "exponential", "beta": 1.0, "eta": None,
        "observed_lambda_fit": obs_fit,
        "n_failures": int(failures), "n_suspensions": max(0, int(units) - int(failures)),
        "total_exposure_h": exposure,
        "mttf": (1.0 / (obs_fit * FIT)) if obs_fit > 0 else float("inf"),
    }
    return _field_update_core(system, component_id, new_dist, fit_meta, fleet, warranty_hours, cost_per_claim, mission_t)


# --------------------------------------------------------------------------
# Assembly + one-shot solve (what the API/frontend consume)
# --------------------------------------------------------------------------
def build_system(component_docs, rbd_node):
    """Assemble an engine `system` from stored component docs + an RBD node."""
    components = []
    for c in component_docs:
        # a component is "redundant" iff it belongs to a redundancy group
        components.append({
            "id": str(c.get("id") or c.get("_id")),
            "name": c.get("name", "Component"),
            "dist": c["dist"],
            "mttr_hours": float(c.get("mttr_hours", 0.0) or 0.0),
            "redundant": bool(c.get("group_id")),
            "group_id": c.get("group_id"),
            "quantity": int(c.get("quantity", 1) or 1),
        })
    if not rbd_node:
        rbd_node = build_rbd_from_components(components) or default_series_rbd([c["id"] for c in components])
    return {"components": components, "rbd": rbd_node}


# --------------------------------------------------------------------------
# Closed-form system R(t) — the "solved equation" behind the curve.
# For an all-exponential system, R_system(t) is exactly a sum of exponentials
# R(t) = Σ cₖ · e^(−μₖ t). We derive it symbolically by expanding the structure
# function over {rate μ -> coefficient} dictionaries. (Weibull members break the
# closed form; common-cause β is handled — it just rescales the rates.)
# --------------------------------------------------------------------------
_RATE_ROUND = 15


def _rk(mu):
    return round(mu, _RATE_ROUND)


def _padd(a, b, sign=1):
    out = dict(a)
    for r, c in b.items():
        out[r] = out.get(r, 0.0) + sign * c
    return out


def _psub(a, b):
    return _padd(a, b, -1)


def _pmul(a, b):
    out = {}
    for ra, ca in a.items():
        for rb, cb in b.items():
            k = _rk(ra + rb)
            out[k] = out.get(k, 0.0) + ca * cb
    return out


def _rate_poly(node, rate_of):
    """Return {rate μ -> coeff} for R(node) assuming exponential leaves."""
    t = node["type"]
    if t == "component":
        return {_rk(rate_of[node["ref"]]): 1.0}
    if t == "series":
        res = {0.0: 1.0}
        for c in node["children"]:
            res = _pmul(res, _rate_poly(c, rate_of))
        return res
    if t == "parallel":
        prod = {0.0: 1.0}
        for c in node["children"]:
            prod = _pmul(prod, _psub({0.0: 1.0}, _rate_poly(c, rate_of)))
        return _psub({0.0: 1.0}, prod)
    if t == "koon":
        k = max(1, int(node.get("k", 1)))
        beta = float(node.get("beta", 0.0) or 0.0)
        children = node["children"]
        n = len(children)
        # each member's reliability in the block is Rᵢ^(1−β) -> scale its rates
        member_polys = [
            {_rk(r * (1.0 - beta)): c for r, c in _rate_poly(ch, rate_of).items()}
            for ch in children
        ]
        ones = [_psub({0.0: 1.0}, mp) for mp in member_polys]
        res = {}
        for size in range(k, n + 1):
            for S in combinations(range(n), size):
                term = {0.0: 1.0}
                Sset = set(S)
                for i in range(n):
                    term = _pmul(term, member_polys[i] if i in Sset else ones[i])
                res = _padd(res, term)
        if beta > 0 and n > 0:
            # common-cause element e^(−β·H̄) with H̄ the mean member rate
            base_rates = []
            for ch in children:
                p = _rate_poly(ch, rate_of)
                base_rates.append(max(p.keys()))  # a component -> its single rate
            res = _pmul(res, {_rk(beta * sum(base_rates) / n): 1.0})
        return res
    raise ValueError(f"cannot expand node type {t}")


def _koon_too_big(node, limit=8):
    if node["type"] in ("koon", "parallel"):
        if len(node.get("children", [])) > limit:
            return True
    for c in node.get("children", []):
        if _koon_too_big(c, limit):
            return True
    return False


def reliability_expression(system, max_terms=40):
    """The solved closed-form R(t) = Σ cₖ e^(−μₖ t) for an all-exponential system."""
    comps = system.get("components", [])
    if not comps:
        return {"kind": "empty"}
    if any((c.get("dist") or {}).get("kind") != "exponential" for c in comps):
        return {"kind": "not_exponential",
                "reason": "This system has a Weibull component, so R(t) is not a simple sum of "
                          "exponentials. The curve still follows R=∏Rᵢ / 1−∏(1−Rᵢ) with each part's own R(t)."}
    if _koon_too_big(system["rbd"]):
        return {"kind": "not_exponential", "reason": "A redundancy group is too large to expand into a closed form."}
    rate_of = {c["id"]: c["dist"]["lambda"] * int(c.get("quantity", 1) or 1) for c in comps}
    try:
        poly = _rate_poly(system["rbd"], rate_of)
    except Exception:
        return {"kind": "not_exponential", "reason": "Could not expand this structure into a closed form."}

    terms = sorted(((mu, c) for mu, c in poly.items() if abs(c) > 0.5), key=lambda x: x[0])
    truncated = len(terms) > max_terms
    shown = terms[:max_terms]
    parts = []
    for i, (mu, c) in enumerate(shown):
        mag = int(round(abs(c)))
        coef = "" if mag == 1 else f"{mag}·"
        body = f"{mag}" if mu <= 0 else f"{coef}e^(−{mu / FIT:.4g} FIT·t)"
        parts.append((("−" if c < 0 else "") + body) if i == 0
                     else f" {'−' if c < 0 else '+'} {body}")
    text = "R(t) = " + "".join(parts) + (" + …" if truncated else "")
    return {
        "kind": "exp_sum",
        "text": text,
        "terms": [{"coeff": int(round(c)), "rate_fit": round(mu / FIT, 4)} for mu, c in shown],
        "truncated": truncated,
        "note": "t is in hours; each rate is in FIT (1 FIT = 10⁻⁹ failures/hour).",
    }


def block_mttf(member_dists, k=1, beta=0.0):
    """MTTF of a redundancy block (k-out-of-n of the members, optional common-cause β)."""
    if not member_dists:
        return None
    comps = [{"id": f"m{i}", "name": f"m{i}", "dist": d} for i, d in enumerate(member_dists)]
    node = {
        "type": "koon",
        "k": max(1, min(int(k or 1), len(comps))),
        "beta": float(beta or 0.0),
        "children": [{"type": "component", "ref": c["id"]} for c in comps],
    }
    return system_mttf({"components": comps, "rbd": node})


def solve_bundle(system, fleet, warranty_hours, cost_per_claim, mission_t=None):
    """Compute the full result set powering all five tabs."""
    if not system["components"]:
        return {"empty": True}
    if mission_t is None:
        mission_t = warranty_hours
    mttf = system_mttf(system)
    return {
        "empty": False,
        "mttf_hours": mttf,
        "mttf_years": mttf / 8760.0,
        "availability": system_availability(system),
        "system_lambda_fit": (1.0 / mttf) / FIT if mttf and mttf != float("inf") else 0.0,
        # Sample the curve out to 2×MTTF so the UI can center MTTF on the x-axis.
        "reliability_curve": reliability_curve(
            system,
            horizon=(2.0 * mttf if mttf and mttf != float("inf") else None),
        ),
        "reliability_expression": reliability_expression(system),
        # exact R(t) at key ages (no curve interpolation/clamping)
        "reliability_milestones": {
            "one_year": system_reliability(system, 8760.0),
            "warranty": system_reliability(system, warranty_hours),
            "mttf": system_reliability(system, mttf),
            "two_mttf": system_reliability(system, 2.0 * mttf),
        },
        "critical_parts": importance_ranking(system, mission_t),
        "warranty": warranty_forecast(system, fleet, warranty_hours, cost_per_claim),
        "config": {"fleet": fleet, "warranty_hours": warranty_hours,
                   "cost_per_claim": cost_per_claim, "mission_t": mission_t},
    }


def deterministic_hash(payload) -> str:
    """Stable hash of an input payload — identical inputs reproduce identical results."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
