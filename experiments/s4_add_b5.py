"""s4_add_b5.py (release 1.4.0): add the mandatory greedy baseline B5 to the S4 bridge on the
uniform-random OBD log and recompute the replay gate with seven algorithms.

Release 1.4.0 makes B5 mandatory in every setting, so the S4 gate must rank seven algorithms,
not six. This script runs, for B5 only and with the same seeds, coins and shuffles as the six
stored algorithms:
  Tier 2   replay of the uniform log as recorded and within-hour shuffled (s4_replay_bias.job);
  Tier 1   the domain-matched simulator at the same horizon T = 14,315 (s4_bcs_bridge.job_tier1);
and then recomputes rho_S (Tier 1 regret ranking vs Tier 2 CTR ranking), rho_shuffle, the
starvation ratio of B5, BCS_R and its one-sided 95% bootstrap lower bound (5,000 resamples,
c2 and c3 held at their measured values), for the six-algorithm set (unchanged, reproduced)
and the seven-algorithm set.
Requires obd_preprocessing/cache/stream_pooled.npz (rebuild_stream_pooled.py) and clean_random.npz.
Outputs: results/s4_b5_runs.csv, results/s4_b5_tier1.csv, results/s4_bcs_seven.json
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

import exp_common as E
import s4_bcs_bridge as B
import s4_replay_bias as R
from mab_benchmark.analysis.guf import bcs_gate

N_BOOT = 5000


def tier2_job(i):
    return R.job(("B5_Greedy", i))


def bcs_r(algs, reg, ctr, csh, c2, c3):
    m1 = [np.mean(reg[a]) for a in algs]; m2 = [-np.mean(ctr[a]) for a in algs]; m3 = [-np.mean(csh[a]) for a in algs]
    rho_s = stats.spearmanr(m1, m2).statistic; rho_sh = stats.spearmanr(m2, m3).statistic
    c1 = min(1, max(0, rho_s / 0.7)); cR = min(1, max(0, rho_sh / 0.7))
    return (c1 + c2 + c3 + cR) / 4, rho_s, rho_sh


def gate(algs, reg, ctr, csh, c2, c3, seed=20261027):
    point, rho_s, rho_sh = bcs_r(algs, reg, ctr, csh, c2, c3)
    rng = np.random.default_rng(seed)
    pick = lambda d: {a: d[a][rng.integers(0, d[a].size, d[a].size)] for a in algs}
    boot = np.array([bcs_r(algs, pick(reg), pick(ctr), pick(csh), c2, c3) for _ in range(N_BOOT)])
    lb = float(np.percentile(boot[:, 0], 5))
    return {"algorithms": algs, "BCS_R_point": round(float(point), 4), "rho_S": float(rho_s), "rho_shuffle": float(rho_sh),
            "BCS_R_lower_bound_5pct": round(lb, 4),
            "BCS_R_ci95": [round(float(np.percentile(boot[:, 0], 2.5)), 4), round(float(np.percentile(boot[:, 0], 97.5)), 4)],
            "P(BCS_R >= 0.9)": float((boot[:, 0] >= 0.9).mean()),
            "rho_shuffle_lower_bound_5pct": float(np.percentile(boot[:, 2], 5)),
            "rho_shuffle_hard_requirement_met": bool(rho_sh >= 0.7),
            "gate": bcs_gate(point, lower_bound=lb)}


def main():
    t1 = pd.read_csv(E.OUT / "s4_bcs_tier1_random_only.csv")
    rb = pd.read_csv(E.OUT / "s4_replay_bias_runs.csv"); rb = rb[rb.stream == "random_only"]
    ref = json.loads((E.OUT / "s4_bcs_replay.json").read_text())["obd_random_only"]
    c2, c3 = ref["c2_arm_independence"], ref["c3_sufficient_horizon"]
    T = int(t1["T"].iloc[0])
    r = np.load(B.C.CACHE_DIR / "clean_random.npz")
    imp = np.bincount(r["item"], minlength=B.K); clk = np.bincount(r["item"], weights=r["click"], minlength=B.K)
    means = clk / imp

    R._init("random_only")
    with ProcessPoolExecutor(2, initializer=R._init, initargs=("random_only",)) as ex:
        t2 = pd.DataFrame(list(ex.map(tier2_job, range(E.N_RUNS)))).drop(columns=["pi"])
    t2.to_csv(E.OUT / "s4_b5_runs.csv", index=False)
    with ProcessPoolExecutor(2) as ex:
        t1b = pd.DataFrame(list(ex.map(B.job_tier1, [("B5_Greedy", i, T, means) for i in range(E.N_RUNS)])))
    t1b.assign(stream="random_only").to_csv(E.OUT / "s4_b5_tier1.csv", index=False)

    six = sorted(t1.algorithm.unique())
    reg = {a: t1[t1.algorithm == a].sort_values("run").regret.to_numpy() for a in six}
    ctr = {a: rb[rb.algorithm == a].sort_values("run").ctr.to_numpy() for a in six}
    csh = {a: rb[rb.algorithm == a].sort_values("run").ctr_shuffled.to_numpy() for a in six}
    acc_rand = rb[rb.algorithm == "B0_Random"].sort_values("run").accepted.to_numpy()
    reg["B5_Greedy"] = t1b.sort_values("run").regret.to_numpy()
    ctr["B5_Greedy"] = t2.sort_values("run").ctr.to_numpy()
    csh["B5_Greedy"] = t2.sort_values("run").ctr_shuffled.to_numpy()
    ratio = float((t2.sort_values("run").accepted.to_numpy() / acc_rand).mean())
    seven = six + ["B5_Greedy"]
    out = {"T_tier1": T, "c2": c2, "c3": c3,
           "B5": {"tier2_mean_ctr": float(ctr["B5_Greedy"].mean()), "tier2_mean_ctr_shuffled": float(csh["B5_Greedy"].mean()),
                  "tier1_mean_regret": float(reg["B5_Greedy"].mean()), "matched_ratio_vs_random": ratio,
                  "starved": ratio < 0.5,
                  "ctr_shuffle_wilcoxon_p": float(stats.wilcoxon(ctr["B5_Greedy"], csh["B5_Greedy"]).pvalue)},
           "six_algorithms": gate(six, reg, ctr, csh, c2, c3),
           "seven_algorithms": gate(seven, reg, ctr, csh, c2, c3),
           "tier1_ranking_seven": sorted(seven, key=lambda a: reg[a].mean()),
           "tier2_ranking_seven": sorted(seven, key=lambda a: -ctr[a].mean()),
           "provenance": E.provenance()}
    E.write_json(out, E.OUT / "s4_bcs_seven.json")
    print(json.dumps({k: v for k, v in out.items() if k != "provenance"}, indent=1))


if __name__ == "__main__":
    main()
