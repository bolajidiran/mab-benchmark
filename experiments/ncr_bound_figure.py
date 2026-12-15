"""ncr_bound_figure.py (release 1.4.0): empirical NCR of the S1 primary cell (K = 10,
T = 10,000, 30 runs) against the NCR-Lai-Robbins bound of Theorem 3.1.

For each seed the instance is known (S1 draws mu_a ~ U(0,1) from the seed), so the
instance complexity C(B) = sum_{a: gap>0} gap_a / KL(mu_a || mu*) and the random gap
mu* - mu_rand are exact. The bound on the NCR at horizon t is
    NCR_LR(t) = C(B) ln t / (t (mu* - mu_rand)),
an asymptotic lower bound for any consistent policy. The ratio NCR(t) / NCR_LR(t)
equals R(t) / (C(B) ln t), the multiple of the Lai-Robbins rate that a policy pays.
Inputs: results/curves_S1_K10_T10000.npz (B5 Greedy curves computed here if absent).
Outputs: results/ncr_bound_S1.json, results/figures/ncr_bound_S1.png
"""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import exp_common as E
from mab_benchmark.environments import BernoulliBandit
from mab_benchmark.runner import BenchmarkRunner

CELL = "S1_K10_T10000"
LABEL = {"FG-TS": "FG-TS", "B3_TS": "B3 Thompson sampling", "B2_UCB1": "B2 UCB1", "B1_EpsGreedy": "B1 epsilon-greedy",
         "B0_Random": "B0 Random", "B5_Greedy": "B5 Greedy"}


def kl(p, q, eps=1e-12):
    p = np.clip(p, eps, 1 - eps); q = np.clip(q, eps, 1 - eps)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def main():
    z = dict(np.load(E.OUT / f"curves_{CELL}.npz"))
    if "B5_Greedy" not in z:
        Env, ekw, rkw = E.CELLS[CELL]; A, akw = E.ALGS["B5_Greedy"]
        z["B5_Greedy"] = BenchmarkRunner(E.N_RUNS).run_setting_curves(A, akw, Env, ekw, **rkw).astype(np.float32)
    seeds = E.SEED_TABLE[:E.N_RUNS]
    C, G = [], []
    for s in seeds:
        m = BernoulliBandit(10, 10_000, seed=s).means; ms = m.max(); gap = ms - m
        C.append(float(np.sum(gap[gap > 0] / kl(m[gap > 0], ms)))); G.append(float(ms - m.mean()))
    C, G = np.array(C), np.array(G)
    t = np.arange(1, 10_001, dtype=float)
    lr = C[:, None] * np.log(np.maximum(t, 2)) / (t * G[:, None])          # (30, T) bound per seed
    out = {"cell": CELL, "C_B_median": float(np.median(C)), "C_B_range": [float(C.min()), float(C.max())],
           "algorithms": {}}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    grid = np.unique(np.geomspace(10, 10_000, 60).astype(int)) - 1
    for a in ["B0_Random", "B1_EpsGreedy", "B5_Greedy", "B2_UCB1", "B3_TS", "FG-TS"]:
        R = z[a].astype(float)
        ncr = R / (t * G[:, None])
        ratio = R[:, -1] / (C * np.log(10_000))
        out["algorithms"][a] = {"NCR_T_median": float(np.median(ncr[:, -1])), "NCR_LR_T_median": float(np.median(lr[:, -1])),
                                "ratio_to_bound_median": float(np.median(ratio)),
                                "ratio_IQR": [float(np.percentile(ratio, 25)), float(np.percentile(ratio, 75))],
                                "runs_below_bound_at_T": int(np.sum(ncr[:, -1] < lr[:, -1]))}
        ax[0].plot(t[grid], np.median(ncr, 0)[grid], label=LABEL[a])
        ax[1].plot(t[grid], np.median(R / (C[:, None] * np.log(np.maximum(t, 2))), 0)[grid], label=LABEL[a])
    ax[0].plot(t[grid], np.median(lr, 0)[grid], "k--", lw=2, label="NCR-Lai-Robbins bound")
    ax[0].set(xscale="log", yscale="log", xlabel="round t", ylabel="median NCR(t)", title="(a) NCR against the bound, S1 K=10")
    ax[1].axhline(1, color="k", ls="--", lw=2)
    ax[1].set(xscale="log", yscale="log", xlabel="round t", ylabel="median NCR(t) / NCR_LR(t)", title="(b) Multiple of the Lai-Robbins rate")
    ax[0].legend(fontsize=7); fig.tight_layout()
    (E.OUT / "figures").mkdir(exist_ok=True)
    fig.savefig(E.OUT / "figures" / "ncr_bound_S1.png", dpi=200)
    out["provenance"] = E.provenance()
    E.write_json(out, E.OUT / "ncr_bound_S1.json")
    print(json.dumps({k: v for k, v in out.items() if k != "provenance"}, indent=1))


if __name__ == "__main__":
    main()
