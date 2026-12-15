"""s4_bcs_lower_bound.py (release 1.4.0): bootstrap interval of BCS_R on S4 and the
lower-bound certification rule.

Since 1.4.0 a setting is certified only when the lower bound of the one-sided 95%
bootstrap interval of its BCS (5th percentile) reaches 0.9; a point pass whose
interval crosses 0.9 is labelled marginal.

Resamples the 30 runs of each algorithm independently in the three inputs of BCS_R
(Tier 1 regret on the domain-matched simulator, Tier 2 replay CTR on the log as
recorded, Tier 2 replay CTR on the within-hour shuffled log), recomputes rho_S and
rho_shuffle and hence BCS_R; c2 and c3 are properties of the log and the horizon and
are held at their measured values. 5,000 resamples.
Inputs: results/s4_bcs_tier1_random_only.csv, results/s4_replay_bias_runs.csv,
results/s4_bcs_replay.json. Output: results/s4_bcs_lower_bound.json
"""
import json
import numpy as np
import pandas as pd
from scipy import stats

import exp_common as E
from mab_benchmark.analysis.guf import bcs_gate

B = 5000
t1 = pd.read_csv(E.OUT / "s4_bcs_tier1_random_only.csv")
rb = pd.read_csv(E.OUT / "s4_replay_bias_runs.csv"); rb = rb[rb.stream == "random_only"]
ref = json.loads((E.OUT / "s4_bcs_replay.json").read_text())["obd_random_only"]
ALGS = sorted(t1.algorithm.unique())
reg = {a: t1[t1.algorithm == a].regret.to_numpy() for a in ALGS}
ctr = {a: rb[rb.algorithm == a].ctr.to_numpy() for a in ALGS}
csh = {a: rb[rb.algorithm == a].ctr_shuffled.to_numpy() for a in ALGS}
c2, c3 = ref["c2_arm_independence"], ref["c3_sufficient_horizon"]


def bcs_r(rg, ct, cs):
    m1 = [np.mean(rg[a]) for a in ALGS]; m2 = [-np.mean(ct[a]) for a in ALGS]; m3 = [-np.mean(cs[a]) for a in ALGS]
    rho_s = stats.spearmanr(m1, m2).statistic; rho_sh = stats.spearmanr(m2, m3).statistic
    c1 = min(1, max(0, rho_s / 0.7)); cR = min(1, max(0, rho_sh / 0.7))
    return (c1 + c2 + c3 + cR) / 4, rho_s, rho_sh


point, rho_s, rho_sh = bcs_r(reg, ctr, csh)
rng = np.random.default_rng(20261027)
boot = []
for _ in range(B):
    pick = lambda d: {a: v[rng.integers(0, v.size, v.size)] for a, v in d.items()}
    boot.append(bcs_r(pick(reg), pick(ctr), pick(csh)))
boot = np.array(boot)
lb = float(np.percentile(boot[:, 0], 5))
out = {"BCS_R_point": round(float(point), 4), "BCS_R_reported": ref["BCS_R"], "rho_S": float(rho_s), "rho_shuffle": float(rho_sh),
       "BCS_R_lower_bound_5pct": round(lb, 4), "BCS_R_ci95": [round(float(np.percentile(boot[:, 0], 2.5)), 4), round(float(np.percentile(boot[:, 0], 97.5)), 4)],
       "P(BCS_R >= 0.9)": float((boot[:, 0] >= 0.9).mean()),
       "rho_shuffle_lower_bound_5pct": float(np.percentile(boot[:, 2], 5)),
       "gate": bcs_gate(point, lower_bound=lb), "resamples": B, "provenance": E.provenance()}
E.write_json(out, E.OUT / "s4_bcs_lower_bound.json")
print(json.dumps({k: v for k, v in out.items() if k != "provenance"}, indent=1))
