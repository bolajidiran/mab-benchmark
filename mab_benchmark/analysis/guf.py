"""
mab_benchmark.analysis.guf
==========================

Grand Unified Optimisation Function (GUF), Contextual Constraint Metric (CCM)
and the two-layer (Pareto + weighted-sum) evaluation of Chapter Three.

Definitions (release 1.4.0)
---------------------------
L(pi; delta)      = (1/T) sum_t max(0, l_t / delta - 1)                 latency violation
V_bw(pi; B)       = (1/T) sum_t max(0, bw_t / B - 1)                    bandwidth violation
CCM(pi; B, delta) = alpha L + (1 - alpha) V_bw,  0 < alpha < 1           feasibility metric
GUF  Gamma(pi)    = w1 NCR + w2 L + w3 V_bw [+ w4 NED]
    subject to  CCM <= tau_CCM  [and NED <= tau_NED]

Latency enters the objective once. Up to release 1.3.0 the objective carried
w3 CCM, whose latency component equals alpha L, so latency was counted twice
(weight w2 + alpha w3). Since 1.4.0 the objective carries only the bandwidth
component of the CCM, and the full CCM is kept as the feasibility constraint.
The extended condition c4 and BCS_ext were removed in 1.4.0: the CCM already
acts as a constraint of the GUF, and BCS_R is the only four-condition BCS.

NED (analysis.ned) enters the objective on settings with an item catalogue;
with no NED supplied the GUF is the three-term objective.

All terms are dimensionless and equal 0 for the ideal policy. The BCS is a
property of the evaluation setting and enters as a certification gate, not as
a constraint of the minimisation (analysis.bcs, analysis.certification).
"""

from __future__ import annotations

import numpy as np

DEFAULT_WEIGHTS = (0.6, 0.2, 0.2)
EXTENDED_WEIGHTS = (0.48, 0.16, 0.16, 0.20)    # w4 = 0.2 for NED, the others scaled by 0.8
TAU_CCM = 0.05
REGIMES = {"2G": {"delta_ms": 200.0, "B_kb": 50.0},
           "4G": {"delta_ms": 100.0, "B_kb": 500.0},
           "WiFi": {"delta_ms": 20.0, "B_kb": 5000.0}}


def latency_violation(latency_ms, delta_ms: float) -> float:
    l = np.asarray(latency_ms, dtype=float)
    if delta_ms <= 0:
        raise ValueError("delta_ms must be > 0")
    return float(np.maximum(0.0, l / delta_ms - 1.0).mean()) if l.size else 0.0


def bandwidth_violation(bandwidth_kb, B_kb: float) -> float:
    bw = np.asarray(bandwidth_kb, dtype=float)
    if B_kb <= 0:
        raise ValueError("B_kb must be > 0")
    return float(np.maximum(0.0, bw / B_kb - 1.0).mean()) if bw.size else 0.0


def ccm(latency_ms, bandwidth_kb, delta_ms: float, B_kb: float, alpha: float = 0.5) -> float:
    """Contextual Constraint Metric, in [0, inf). CCM = 0 iff every round meets both budgets."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    return alpha * latency_violation(latency_ms, delta_ms) + (1.0 - alpha) * bandwidth_violation(bandwidth_kb, B_kb)


def guf_value(ncr_value: float, L: float, v_bw: float, weights=DEFAULT_WEIGHTS, ned_value: float | None = None) -> float:
    """Gamma = w1 NCR + w2 L + w3 V_bw (+ w4 NED). Pass NCR (analysis.ncr), the latency
    violation L and the bandwidth violation V_bw, not the CCM."""
    w = tuple(weights)
    if ned_value is None and len(w) != 3:
        raise ValueError("three weights for the three-term GUF")
    if ned_value is not None and len(w) != 4:
        raise ValueError("four weights when NED is supplied")
    if min(w) <= 0 or abs(sum(w) - 1.0) > 1e-9:
        raise ValueError("weights must be positive and sum to 1")
    terms = [ncr_value, L, v_bw] + ([ned_value] if ned_value is not None else [])
    if min(terms) < 0:
        raise ValueError("NCR, L, V_bw and NED are non-negative")
    return float(sum(a * b for a, b in zip(w, terms)))


def feasible(ccm_value: float, ned_value: float | None = None, tau_ccm: float = TAU_CCM, tau_ned: float = 0.60) -> bool:
    return bool(ccm_value <= tau_ccm and (ned_value is None or ned_value <= tau_ned))


def is_dominated(v, w) -> bool:
    """True if objective vector v is dominated by w (lower is better on every objective)."""
    v, w = np.asarray(v, float), np.asarray(w, float)
    return bool(np.all(w <= v) and np.any(w < v))


def dominators(points: dict, name) -> list:
    return [b for b, w in points.items() if b != name and is_dominated(points[name], w)]


def compute_pareto_front(points: dict) -> list:
    """points: {policy: (NCR, L, V_bw, ...)}. Returns the Pareto-optimal policies, input order."""
    return [a for a in points if not dominators(points, a)]


def weight_sweep(points: dict, w1_values=(0.4, 0.5, 0.6, 0.7, 0.8)) -> dict:
    """Layer 2: rank by Gamma for each w1, the remainder split evenly between w2 and w3."""
    out = {}
    for w1 in w1_values:
        w = (w1, (1 - w1) / 2, (1 - w1) / 2)
        g = {a: guf_value(v[0], v[1], v[2], w) for a, v in points.items()}
        out[w1] = {"gamma": g, "ranking": sorted(g, key=g.get)}
    rankings = [v["ranking"] for v in out.values()]
    return {"by_w1": out, "stable": all(r == rankings[0] for r in rankings)}


def regional_dispersion(values_by_regime: dict) -> dict:
    """Regional fairness diagnostic: dispersion of a per-regime quantity (NCR or CCM)
    across connectivity regimes, {regime: value}. Reports the range, the coefficient of
    variation and the worst regime; a policy is regionally even when the range is 0."""
    v = np.array(list(values_by_regime.values()), float)
    worst = max(values_by_regime, key=values_by_regime.get)
    mean = float(v.mean())
    return {"range": float(v.max() - v.min()), "cv": float(v.std(ddof=0) / mean) if mean > 0 else 0.0,
            "worst_regime": worst, "values": {k: float(x) for k, x in values_by_regime.items()}}


BCS_GATE = 0.9


def bcs_gate(bcs_value, threshold: float = BCS_GATE, lower_bound: float | None = None) -> dict:
    """Certification gate of a setting. Since 1.4.0 a setting is certified only when the
    lower bound of the bootstrap interval of its BCS reaches the threshold; a point pass
    whose interval crosses the threshold is labelled marginal. bcs_value None means the BCS
    was not computed (no Tier 2 evidence), which does not pass the gate."""
    if bcs_value is None:
        return {"bcs": None, "threshold": threshold, "lower_bound": lower_bound, "status": "not computed", "certifiable": False}
    point = float(bcs_value) >= threshold
    if lower_bound is None:
        status = "point pass, interval not computed" if point else "fail"
        cert = False
    else:
        cert = point and float(lower_bound) >= threshold
        status = "certified" if cert else ("marginal" if point else "fail")
    return {"bcs": float(bcs_value), "threshold": threshold, "lower_bound": lower_bound, "status": status, "certifiable": bool(cert)}


def run_gap5_pipeline(points: dict, w1_values=(0.4, 0.5, 0.6, 0.7, 0.8), bcs=None, bcs_lower=None) -> dict:
    """Two-layer GUF evaluation: Pareto front first (no weights), then the
    weighted-sum sweep, both on (NCR, L, V_bw); the setting's BCS decides only
    whether the resulting ranking is certifiable."""
    front = compute_pareto_front(points)
    return {"pareto_front": front,
            "dominated_by": {a: dominators(points, a) for a in points},
            "sweep": weight_sweep(points, w1_values),
            "gate": bcs_gate(bcs, lower_bound=bcs_lower)}
