"""
mab_benchmark.analysis.ers
==========================

Estimator Reliability Score (ERS), Chapter Three (Novel Contribution 5).

The ERS assembles three diagnostics from the off-policy evaluation literature
into one admissibility decision for an estimator g of a policy value V on a
setting S, tied to the effect the study pre-registers.

    RelRMSE   = sqrt(E[(g - V)^2]) / V
    delta_min = z_0.975 sqrt(2) RelRMSE  (about 2.772 RelRMSE): the smallest relative
                difference in policy value resolvable at the 5% level
    q1 = clip(Delta_target / delta_min, 0, 1)             accuracy
    q2 = clip(coverage of the nominal 95% interval / 0.95, 0, 1)   calibration
    q3 = clip(ESS_frac / 0.10, 0, 1)                      overlap
         ESS = (sum w)^2 / sum w^2 (Kish), ESS_frac = ESS / n
    ERS = (q1 + q2 + q3) / 3
    admissible  <=>  ERS >= 0.9  and  min(q1, q2, q3) > 0   (the veto)
    since 1.4.0, with replications available: admissible only when the lower bound
    (5th percentile) of the bootstrap of the ERS over replications also reaches 0.9;
    a point pass whose lower bound does not is "marginal" (ers_lower_bound)

The ERS needs a reference value V (an on-policy log or a fully observed
environment). Without one, q1 and q2 are undefined, the score is reported as
None and q3 alone is reported as the overlap diagnostic.
"""
from __future__ import annotations

import math
import numpy as np

Z975 = 1.959963984540054
GATE = 0.9
ESS_REF = 0.10


def _clip(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def rel_rmse(estimates, V: float) -> float:
    e = np.asarray(estimates, float)
    if V == 0:
        raise ValueError("reference value must be non-zero")
    return float(math.sqrt(np.mean((e - V) ** 2)) / abs(V))


def delta_min(rrmse: float) -> float:
    return Z975 * math.sqrt(2.0) * rrmse


def coverage(lower, upper, V: float) -> float:
    lo, up = np.asarray(lower, float), np.asarray(upper, float)
    return float(np.mean((lo <= V) & (V <= up))) if lo.size else float('nan')


def kish_ess(weights) -> float:
    w = np.asarray(weights, float)
    s2 = float((w ** 2).sum())
    return float(w.sum() ** 2 / s2) if s2 > 0 else 0.0


def ers(rrmse: float | None, cov: float | None, ess_frac: float, delta_target: float) -> dict:
    """ERS from the three raw diagnostics. Pass rrmse=None or cov=None when no
    reference value exists."""
    q3 = _clip(ess_frac / ESS_REF)
    if rrmse is None or cov is None:
        return {"q1": None, "q2": None, "q3": q3, "ERS": None, "admissible": False,
                "binding": "no reference value: ERS undefined, overlap reported alone"}
    dm = delta_min(rrmse)
    q1 = 1.0 if dm == 0 else _clip(delta_target / dm)
    q2 = _clip(cov / 0.95)
    score = (q1 + q2 + q3) / 3.0
    qs = {"q1 accuracy": q1, "q2 calibration": q2, "q3 overlap": q3}
    veto = min(qs.values()) <= 0.0
    binding = min(qs, key=qs.get)
    return {"rel_rmse": rrmse, "delta_min": dm, "q1": q1, "q2": q2, "q3": q3, "ERS": score,
            "veto": veto, "admissible": bool(score >= GATE and not veto), "binding": binding}


def score_estimators(results: dict, V: float, delta_target: float, ess_frac: float) -> dict:
    """results: {name: {"estimates": [...], "lower": [...], "upper": [...]}} over
    repeated evaluation samples. Returns the ERS of each estimator and the condition
    that binds across the set."""
    out = {}
    for name, r in results.items():
        rr = rel_rmse(r["estimates"], V)
        cv = coverage(r["lower"], r["upper"], V) if "lower" in r else None
        out[name] = ers(rr, cv, ess_frac, delta_target)
    adm = [k for k, v in out.items() if v["admissible"]]
    binds = {}
    for v in out.values():
        binds[v["binding"]] = binds.get(v["binding"], 0) + 1
    return {"estimators": out, "admissible": adm, "binding_counts": binds}


def ers_lower_bound(result: dict, V: float, delta_target: float, ess_frac: float,
                    n_boot: int = 2000, seed: int = 0) -> dict:
    """Bootstrap the replications of one estimator ({"estimates", "lower", "upper"}) and
    return the point ERS, the lower bound (5th percentile) and the gate status: certified
    only when the lower bound reaches 0.9 and no condition is zero (Supplementary File S5, A1)."""
    est = np.asarray(result["estimates"], float); lo = np.asarray(result["lower"], float); up = np.asarray(result["upper"], float)
    point = ers(rel_rmse(est, V), coverage(lo, up, V), ess_frac, delta_target)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, est.size, est.size)
        vals.append(ers(rel_rmse(est[i], V), coverage(lo[i], up[i], V), ess_frac, delta_target)["ERS"])
    lb = float(np.percentile(vals, 5))
    ok = point["admissible"] and lb >= GATE
    status = "admissible" if ok else ("marginal" if point["admissible"] else "refused")
    return {**point, "ERS_lower_bound": lb, "status": status, "admissible": bool(ok)}
