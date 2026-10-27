"""
mab_benchmark.analysis.ned
==========================

Normalised Ecosystem Deficit (NED), Chapter Three (Novel Contribution 4).

The NED measures what a policy does to the catalogue it draws from over a
horizon of T rounds, normalised against the uniform policy B0 in the same way
as the NCR. It is reward-free and needs no propensities: it is a functional of
the action sequence alone.

Definitions (A items, K placed per round, N_a(T) placements of item a):
    C(pi, T)   = E |{a : N_a(T) >= 1}|                         catalogue reach
    C0(T)      = A (1 - (1 - K/A)^T)                           reach of B0 (closed form)
    D(pi, T)   = 1 - C(pi, T) / C0(T), clipped to [0, 1]       coverage deficit
    G(pi, T)   = sum_a sum_b |N_a - N_b| / (2 A sum_a N_a)     exposure Gini
    NED(pi, T) = beta D + (1 - beta) G,  0 < beta < 1, default beta = 0.5
    feasibility gate: NED <= tau_NED, default tau_NED = 0.60
    drift      = Jensen-Shannon divergence (base 2) between the exposure
                 distributions of the first and second halves of the horizon
                 (reported beside the NED, not inside it)

The closed form C0(T) is exact for a uniform policy that places K distinct
items per round (each item is missed in a round with probability 1 - K/A);
tests/test_ned.py checks it against Monte Carlo.
"""
from __future__ import annotations

import numpy as np

BETA = 0.5
TAU_NED = 0.60


def uniform_reach(A: int, K: int, T: int) -> float:
    """Closed-form expected reach of the uniform policy, C0(T) = A (1 - (1 - K/A)^T)."""
    if not (A >= 1 and 1 <= K <= A and T >= 0):
        raise ValueError("need A >= 1, 1 <= K <= A, T >= 0")
    return float(A * (1.0 - (1.0 - K / A) ** T))


def exposure_counts(actions, A: int) -> np.ndarray:
    """N_a(T) from an action sequence. `actions` may be a 1-D array of item ids or a
    T x K array of slates."""
    a = np.asarray(actions, dtype=int).ravel()
    if a.size and (a.min() < 0 or a.max() >= A):
        raise ValueError("item ids must lie in [0, A)")
    return np.bincount(a, minlength=A).astype(float)


def gini(counts) -> float:
    """Gini coefficient of a non-negative exposure vector (sorted form)."""
    x = np.sort(np.asarray(counts, dtype=float))
    if x.size == 0 or x.sum() == 0:
        return 0.0
    n = x.size
    return float((2.0 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def gini_double_sum(counts) -> float:
    """Literal double-sum form, sum_a sum_b |N_a - N_b| / (2 A sum N); equals gini()."""
    x = np.asarray(counts, dtype=float)
    if x.sum() == 0:
        return 0.0
    return float(np.abs(x[:, None] - x[None, :]).sum() / (2.0 * x.size * x.sum()))


def coverage_deficit(reach: float, A: int, K: int, T: int) -> float:
    c0 = uniform_reach(A, K, T)
    return float(min(1.0, max(0.0, 1.0 - reach / c0))) if c0 > 0 else 0.0


def ned(counts, A: int, K: int, T: int, beta: float = BETA) -> dict:
    """NED of one realised trajectory (exposure counts over T rounds)."""
    if not 0.0 < beta < 1.0:
        raise ValueError("beta must lie in (0, 1)")
    counts = np.asarray(counts, dtype=float)
    reach = float((counts >= 1).sum())
    D = coverage_deficit(reach, A, K, T)
    G = gini(counts)
    return {"reach": reach, "C0": uniform_reach(A, K, T), "D": D, "G": G, "NED": beta * D + (1 - beta) * G}


def js_divergence(p, q) -> float:
    p = np.asarray(p, float); q = np.asarray(q, float)
    p = p / p.sum() if p.sum() else p; q = q / q.sum() if q.sum() else q
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float((a[mask] * np.log2(a[mask] / b[mask])).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def drift(actions, A: int) -> float:
    """JS divergence between the exposure of the first and second half of a trajectory
    (rows of `actions` are rounds)."""
    a = np.asarray(actions, dtype=int)
    h = a.shape[0] // 2
    return js_divergence(exposure_counts(a[:h], A), exposure_counts(a[h:], A))


def ned_rollouts(trajectories, A: int, K: int, beta: float = BETA) -> dict:
    """Mean and standard deviation of NED and its components over several roll-outs.
    `trajectories` is a list of T x K (or length-T) action arrays."""
    rows = []
    for tr in trajectories:
        tr = np.asarray(tr, dtype=int)
        T = tr.shape[0]
        r = ned(exposure_counts(tr, A), A, K, T, beta)
        r["drift"] = drift(tr.reshape(T, -1), A)
        rows.append(r)
    out = {}
    for k in ("reach", "D", "G", "NED", "drift"):
        v = np.array([r[k] for r in rows])
        out[k] = float(v.mean()); out[k + "_sd"] = float(v.std(ddof=1)) if v.size > 1 else 0.0
    out["C0"] = rows[0]["C0"]; out["n_rollouts"] = len(rows)
    return out


def ned_gate(value: float, tau: float = TAU_NED) -> dict:
    return {"NED": float(value), "tau_NED": tau, "feasible": bool(value <= tau)}
