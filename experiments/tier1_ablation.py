"""Tier 1 calibration ablation for the S4 BCS.

Question: does the OBD-calibrated Tier 1 carry anything beyond structural
parameters (K, click-rate scale, spread of gaps)? Three Tier 1 variants, each
run with the exact Tier 1 protocol of experiments/s4_bcs_bridge.py (job_tier1):
  V0 original : item click rates of the uniform log, item identity kept
  V1 permuted : the same 80 click rates, shuffled across items (10 shuffles)
  V2 beta     : 80 means drawn from a Beta matched by moments to the 80 item
                click rates (10 draws); no OBD item value used directly
Each variant: six algorithms x 30 runs (SEED_TABLE[0:30]), T = 14,315.
rho_S is computed against the fixed Tier 2 replay ranking (random-only log)
of results/s4_bcs_bridge.json.

Thesis: Section 4.8.4, Table 4.14a (also Section 3.5.2.3, Table 3.5a).
Run from this folder:  python tier1_ablation.py      (about 5 min on 2 cores)
Output: results/s4_tier1_ablation.json
Item click rates come from ../obd_preprocessing/cache/clean_random.npz when the
cache exists, otherwise from results/s4_item_ctr_random.json (the same 80 values).
"""
import json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from mab_benchmark.runner import SEED_TABLE, run_streams
from mab_benchmark.baselines import RandomPolicy, EpsilonGreedy, UCB1, ThompsonSampling
from mab_benchmark.analysis.bcs import BCSCalculator
from mab_benchmark.core import BanditAlgorithm

K, T = 80, 14315
ALGS6 = ["B0_Random", "B1_EpsGreedy", "B2_UCB1", "B3_TS", "FG-TS", "BernoulliTS_Zozotown"]
TIER2 = ['BernoulliTS_Zozotown', 'B1_EpsGreedy', 'B3_TS', 'FG-TS', 'B0_Random', 'B2_UCB1']
P_IND = 0.9997  # 1-hour bins, as in the primary BCS
_CACHE = REPO / "obd_preprocessing" / "cache" / "clean_random.npz"
_SAVED = HERE / "results" / "s4_item_ctr_random.json"
if _CACHE.exists():
    _r = np.load(_CACHE)
    _imp = np.bincount(_r["item"], minlength=K)
    _clk = np.bincount(_r["item"], weights=_r["click"], minlength=K)
    MEANS = _clk / _imp
else:
    MEANS = np.array(json.load(open(_SAVED)))
PRI = json.load(open(REPO / "obd_preprocessing" / "zozotown_prior_bts_all.json"))


class FeelGoodTS(BanditAlgorithm):            # copied from obd_preprocessing/common.py
    def __init__(self, n_arms, lambda_=0.5, alpha_0=1.0, beta_0=1.0):
        self.lambda_, self.alpha_0, self.beta_0 = lambda_, alpha_0, beta_0
        super().__init__(n_arms, context_dim=0)
    def reset(self):
        self.alpha = np.full(self.n_arms, self.alpha_0); self.beta = np.full(self.n_arms, self.beta_0)
        self.counts = np.zeros(self.n_arms, dtype=int)
    def choose_arm(self, t, context=None):
        theta = np.random.beta(self.alpha, self.beta)
        return int(np.argmax(theta + self.lambda_ * np.sqrt(np.log(t + 1) / (self.counts + 1))))
    def update(self, arm, reward, t, context=None):
        r = float(np.clip(reward, 0, 1)); self.alpha[arm] += r; self.beta[arm] += 1 - r; self.counts[arm] += 1


class BernoulliTSZozotown(BanditAlgorithm):   # copied from obd_preprocessing/common.py
    def __init__(self, n_arms, **kw):
        self.alpha_0 = np.array(PRI["alpha"], float); self.beta_0 = np.array(PRI["beta"], float)
        super().__init__(n_arms, context_dim=0)
    def reset(self):
        self.alpha = self.alpha_0.copy(); self.beta = self.beta_0.copy(); self.counts = np.zeros(self.n_arms, dtype=int)
    def choose_arm(self, t, context=None):
        return int(np.argmax(np.random.beta(self.alpha, self.beta)))
    def update(self, arm, reward, t, context=None):
        r = float(np.clip(reward, 0, 1)); self.alpha[arm] += r; self.beta[arm] += 1 - r; self.counts[arm] += 1


def make(name, seed):
    return {"B0_Random": lambda: RandomPolicy(K, seed=seed), "B1_EpsGreedy": lambda: EpsilonGreedy(K, epsilon=0.1),
            "B2_UCB1": lambda: UCB1(K), "B3_TS": lambda: ThompsonSampling(K, reward_type="bernoulli"),
            "FG-TS": lambda: FeelGoodTS(K, lambda_=0.5), "BernoulliTS_Zozotown": lambda: BernoulliTSZozotown(K)}[name]()


def job(args):                                # identical protocol to job_tier1
    variant, rep, name, i, means = args
    seed = SEED_TABLE[i]; rng, a_seed = run_streams(seed); np.random.seed(a_seed)
    alg = make(name, a_seed); u = rng.random(T); reg = 0.0; mstar = means.max()
    for t in range(1, T + 1):
        a = alg.choose_arm(t); alg.update(a, float(u[t - 1] < means[a]), t); reg += mstar - means[a]
    return variant, rep, name, i, reg


def rho(rank1, rank2):
    return float(stats.spearmanr([rank1.index(n) for n in ALGS6], [rank2.index(n) for n in ALGS6]).statistic)


def main():
    m, v = MEANS.mean(), MEANS.var(ddof=1)
    k = m * (1 - m) / v - 1; a_b, b_b = m * k, (1 - m) * k
    envs = [("V0_original", 0, MEANS)]
    for r in range(10):
        envs.append(("V1_permuted", r, np.random.default_rng([2026, 1, r]).permutation(MEANS)))
    for r in range(10):
        envs.append(("V2_beta", r, np.random.default_rng([2026, 2, r]).beta(a_b, b_b, K)))
    jobs = [(vn, rep, n, i, mu) for vn, rep, mu in envs for n in ALGS6 for i in range(30)]
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(job, jobs, chunksize=4))
    out = {"beta_fit": {"a": a_b, "b": b_b, "mean": m, "sd": float(np.sqrt(v))}, "T": T, "runs": 30, "cells": []}
    for vn, rep, mu in envs:
        reg = {n: np.mean([x[4] for x in res if x[0] == vn and x[1] == rep and x[2] == n]) for n in ALGS6}
        rank1 = sorted(ALGS6, key=lambda n: reg[n])
        r6 = rho(rank1, TIER2)
        five = [n for n in ALGS6 if n != "BernoulliTS_Zozotown"]
        r5 = float(stats.spearmanr([sorted(five, key=lambda n: reg[n]).index(n) for n in five],
                                   [[x for x in TIER2 if x in five].index(n) for n in five]).statistic)
        b = BCSCalculator.compute(r6, P_IND, K, T)
        out["cells"].append({"variant": vn, "rep": rep, "mean_range": [float(mu.min()), float(mu.max())],
                             "rho6": r6, "rho5_uniform_prior": r5, "BCS": b["BCS"], "band": b["band"],
                             "tier1_ranking": rank1, "mean_regret": reg})
        print(vn, rep, round(r6, 3), round(r5, 3), b["BCS"], b["band"], rank1, flush=True)
    json.dump(out, open(HERE / "results" / "s4_tier1_ablation.json", "w"), indent=2)


if __name__ == "__main__":
    main()
