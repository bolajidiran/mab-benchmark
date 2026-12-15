"""
bcs_error_rates.py: false-pass and false-fail rates of the BCS_R certification gate
on fully observed instances whose online ranking is known.

Why. The KuaiRec test (kuairec_bias.py) showed the gate passing one faithful
replay and failing one biased replay on one real instance. One success does not
estimate how often the gate certifies an unfaithful replay (false pass) or
refuses a faithful one (false fail). This script estimates both rates on many
fully observed instances where the online truth is computable.

Instances. Fully observed user x item click matrices (the KuaiRec design, but
synthetic so that many can be drawn): n_users = 1,000;
latent dimension 8; click probability logistic(u.v + b_i) with the intercept
set so that the mean click rate is 0.03 or 0.10; one binary realisation R
per instance (fully observed, as KuaiRec is after thresholding); K in {20, 50};
5 instances per (K, click-rate) cell: 20 instances, 100 settings. A round draws a user uniformly; the reward of
item a is R[user, a].

Log conditions per instance (uniform-random logging, propensity 1/K, n = K * T rows):
  IID          user and item drawn independently each row (replay assumptions hold)
  BURSTY_m     the OBD burst structure (mab_benchmark.replay.bursty_uniform_log,
               slate 3, one user per session, geometric repeats with mean m),
               m in {4, 16}
  DRIFT        user population drifts through the log: users are ordered along a
               random taste direction and row i draws its user from a band of 100
               users centred at position i/n (every user equally frequent overall)
  DRIFT_BURSTY_16  drift and bursts together
Every logged replay is also replayed after shuffling within windows of T rows
(rho_shuffle, condition cR).

Algorithms (kuairec_bias.State): B0 Random, B1 epsilon-Greedy (0.1), B2 UCB1,
B3 Thompson sampling, FG-TS (0.5), Greedy (epsilon = 0). T = 5,000; 10 runs per
algorithm and condition (seeds SEED_TABLE[0..9]).

Truth.   ONLINE ranking: mean realised CTR over 10 online runs on the instance.
Tier 2.  Replay ranking of the logged data (mean CTR over 10 runs).
Tier 1.  A bias-free Bernoulli simulator calibrated from the log (item click rates
         estimated from the log; users ignored), ranked by mean CTR over 10 runs.
         This is the OBD-calibrated design of Chapter Three: the Tier 1 simulator
         is fitted to the data, not to the truth.
Gate.    BCSCalculator.compute_replay: c1 = rho_S(Tier 1, Tier 2) / 0.7,
         c2 = p_indep / 0.9 (share of item pairs whose CTR series over 24 equal
         log bins have |Spearman rho| <= 0.3), c3 from (K, T), cR = rho_shuffle / 0.7;
         certifiable iff BCS_R >= 0.9 and rho_shuffle >= 0.7. Starved algorithms
         (matched events < 0.5 x Random) are excluded from the rankings, as in S4.
         Variant "LB": the same rule applied to the 5th percentile of BCS_R over
         200 bootstrap resamples of runs (proposal A1 of Supplementary File S5).
Faithful. rho(Tier 2 ranking, ONLINE ranking) >= 0.7 over the non-starved
         algorithms (primary label); secondary label: Tier 2 and ONLINE agree on the
         best algorithm.

Output: results/bcs_error_rates_30runs.csv (one row per instance x condition) and
        results/bcs_error_rates_30runs.json (rates with Wilson 95% intervals).
Run: python bcs_error_rates.py --jobs 2
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

import exp_common as E
from mab_benchmark.runner import SEED_TABLE
from mab_benchmark import replay as RP
from mab_benchmark.analysis.bcs import BCSCalculator
from kuairec_bias import State, block_replay, ALGS

T = 5_000
N_RUNS = 30
SLATE = 3
N_USERS = 1_000
DIM = 8
KS = (20, 50)
CTRS = (0.03, 0.10)
REPS = 5
CONDS = ["IID", "BURSTY_4", "BURSTY_16", "DRIFT", "DRIFT_BURSTY_16"]
N_BOOT = 200


class MatrixBandit:
    def __init__(self, K, ctr, inst_seed):
        rng = np.random.default_rng([inst_seed, K, int(ctr * 1000)])
        U = rng.normal(0, 1, (N_USERS, DIM)) / np.sqrt(DIM)
        V = rng.normal(0, 1, (K, DIM)) * 1.5
        b = rng.normal(0, 0.5, K)
        z = U @ V.T + b
        lo, hi = -15.0, 5.0                                   # intercept so mean prob = ctr
        for _ in range(60):
            mid = (lo + hi) / 2
            if (1 / (1 + np.exp(-(z + mid)))).mean() > ctr: hi = mid
            else: lo = mid
        P = 1 / (1 + np.exp(-(z + (lo + hi) / 2)))
        self.R = (rng.random(P.shape) < P).astype(float)
        self.K, self.n_users = K, N_USERS
        self.means = self.R.mean(0); self.mu_star = float(self.means.max())
        self.order = np.argsort(U @ rng.normal(0, 1, DIM))

    def pull(self, a, rng):
        return self.R[rng.integers(0, self.n_users), a]

    def regret_increment(self, a):
        return self.mu_star - self.means[a]


def make_log(kind, env, seed):
    rng = np.random.default_rng([seed, 31])
    n = env.K * T
    if kind == "IID":
        arms = rng.integers(0, env.K, n); users = rng.integers(0, env.n_users, n)
        return arms, env.R[users, arms]
    if kind == "DRIFT":
        arms = rng.integers(0, env.K, n)
        users = drift_users(env, n, rng)
        return arms, env.R[users, arms]
    m = float(kind.split("_")[-1])
    arms, sess = RP.bursty_uniform_log(n, env.K, slate=SLATE, mean_repeats=m, rng=rng)
    if kind.startswith("DRIFT"):
        first = np.r_[0, np.flatnonzero(np.diff(sess)) + 1]
        su = drift_users(env, sess.max() + 1, rng)
        users = su[sess]
    else:
        users = rng.integers(0, env.n_users, sess.max() + 1)[sess]
    return arms, env.R[users, arms]


def drift_users(env, n, rng, band=100):
    """Users ordered along one taste direction; row i draws a user from a band of
    width `band` centred at position i/n of that order, so the user population
    drifts through the log (as audiences change over a day) while every user
    appears equally often overall and the item propensity stays 1/K."""
    order = env.order
    centre = (np.arange(n) * (env.n_users - band)) // max(n - 1, 1)
    return order[centre + rng.integers(0, band, n)]


def online_ctr(name, K, means_or_env, seed, bernoulli=False):
    st = State(name, K, np.random.default_rng([seed, 11, ALGS.index(name)]))
    rng = np.random.default_rng([seed, 5]); clk = 0.0
    for t in range(1, T + 1):
        a = int(st.choose(1, t)[0])
        r = float(rng.random() < means_or_env[a]) if bernoulli else means_or_env.pull(a, rng)
        st.update(a, r); clk += r
    return clk / T


def p_indep(arms, rew, K, bins=24):
    b = (np.arange(arms.size) * bins) // arms.size
    imp = np.zeros((K, bins)); clk = np.zeros((K, bins))
    np.add.at(imp, (arms, b), 1); np.add.at(clk, (arms, b), rew)
    ctr = clk / np.maximum(imp, 1)
    if np.all(ctr.std(1) == 0):
        return 1.0
    rho = stats.spearmanr(ctr.T).statistic
    rho = np.nan_to_num(rho, nan=0.0)
    iu = np.triu_indices(K, 1)
    return float((np.abs(rho[iu]) <= 0.3).mean())


def rank_of(m):
    return sorted(m, key=lambda a: -m[a])


def rho(r1, r2):
    common = [a for a in r1 if a in r2]
    if len(common) < 3:
        return np.nan
    return float(stats.spearmanr([r1.index(a) for a in common], [r2.index(a) for a in common]).statistic)


def instance_job(args):
    K, ctr, rep = args
    env = MatrixBandit(K, ctr, 7000 + rep)
    seeds = SEED_TABLE[:N_RUNS]
    on = {a: np.array([online_ctr(a, K, env, s) for s in seeds]) for a in ALGS}
    rows = []
    for cond in CONDS:
        rep_ctr, rep_n, sh_ctr = {a: [] for a in ALGS}, {a: [] for a in ALGS}, {a: [] for a in ALGS}
        pind = []; t1 = {a: [] for a in ALGS}
        for i, s in enumerate(seeds):
            arms, rew = make_log(cond, env, s)
            perm = RP.shuffle_within_windows(np.arange(arms.size) // T, np.random.default_rng([s, 13]))
            pind.append(p_indep(arms, rew, K))
            est = np.bincount(arms, rew, K) / np.maximum(np.bincount(arms, minlength=K), 1)
            for a in ALGS:
                st = State(a, K, np.random.default_rng([s, 11, ALGS.index(a)]))
                n, c = block_replay(st, arms, rew); rep_ctr[a].append(c / n if n else np.nan); rep_n[a].append(n)
                st = State(a, K, np.random.default_rng([s, 11, ALGS.index(a)]))
                n2, c2 = block_replay(st, arms[perm], rew[perm]); sh_ctr[a].append(c2 / n2 if n2 else np.nan)
                t1[a].append(online_ctr(a, K, est, s, bernoulli=True))
        rep_ctr = {a: np.array(v) for a, v in rep_ctr.items()}; sh_ctr = {a: np.array(v) for a, v in sh_ctr.items()}
        t1 = {a: np.array(v) for a, v in t1.items()}
        ratios = RP.matched_ratios({a: np.array(v) for a, v in rep_n.items()})
        keep = [a for a in ALGS if ratios[a] >= 0.5]

        def gate(idx):
            m2 = {a: np.nanmean(rep_ctr[a][idx]) for a in keep}
            ms = {a: np.nanmean(sh_ctr[a][idx]) for a in keep}
            m1 = {a: np.nanmean(t1[a][idx]) for a in keep}
            r2, rs, r1 = rank_of(m2), rank_of(ms), rank_of(m1)
            rho1 = rho(r1, r2); rsh = rho(r2, rs)
            res = BCSCalculator.compute_replay(np.nan_to_num(rho1), float(np.mean(pind)), K, T,
                                               np.nan_to_num(rsh), {a: ratios[a] for a in keep})
            return res, r2, rho1, rsh
        full = np.arange(N_RUNS)
        res, r2, rho1, rsh = gate(full)
        r_on = rank_of({a: on[a].mean() for a in keep})
        fid = rho(r2, r_on)
        rng = np.random.default_rng([K, rep, CONDS.index(cond), 77])
        boots = [gate(rng.integers(0, N_RUNS, N_RUNS))[0]["BCS_R"] for _ in range(N_BOOT)]
        lb = float(np.percentile(boots, 5))
        rows.append({"K": K, "ctr": ctr, "instance": rep, "condition": cond, "kept": "|".join(keep),
                     "starved": "|".join(a for a in ALGS if a not in keep),
                     "rho_tier1_tier2": rho1, "p_indep": float(np.mean(pind)), "rho_shuffle": rsh,
                     "BCS_R": res["BCS_R"], "BCS_R_lb5": lb,
                     "certified_point": bool(res["BCS_R"] >= 0.9 and rsh >= 0.7),
                     "certified_lb": bool(lb >= 0.9 and rsh >= 0.7),
                     "rho_replay_vs_online": fid, "faithful": bool(fid >= 0.7),
                     "best_agrees": bool(r2[0] == r_on[0]),
                     "replay_ranking": "|".join(r2), "online_ranking": "|".join(r_on)})
    return rows


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n
    c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float((c - h) / d), float((c + h) / d)]


def rates(df, gate_col, label_col):
    fp_n = int((~df[label_col]).sum()); fp_k = int((df[gate_col] & ~df[label_col]).sum())
    ff_n = int(df[label_col].sum()); ff_k = int((~df[gate_col] & df[label_col]).sum())
    return {"unfaithful_settings": fp_n, "false_pass": fp_k, "false_pass_rate": fp_k / fp_n if fp_n else None,
            "false_pass_ci95": wilson(fp_k, fp_n),
            "faithful_settings": ff_n, "false_fail": ff_k, "false_fail_rate": ff_k / ff_n if ff_n else None,
            "false_fail_ci95": wilson(ff_k, ff_n),
            "accuracy": float((df[gate_col] == df[label_col]).mean())}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); t0 = time.time()
    grid = list(itertools.product(KS, CTRS, range(REPS)))
    if a.smoke:
        grid = grid[:2]
    cache = E.OUT / "bcs_err_cache_30"; cache.mkdir(exist_ok=True)
    key = lambda g: cache / ("%d_%s_%d.json" % (g[0], g[1], g[2]))
    rows = []
    for g in grid:
        if key(g).exists():
            rows += json.load(open(key(g)))
    todo = [g for g in grid if not key(g).exists()]
    print(len(grid) - len(todo), "cached;", len(todo), "to run", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        for k, (g, r) in enumerate(zip(todo, ex.map(instance_job, todo))):
            json.dump(r, open(key(g), "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o)); rows += r
            print(k + 1, "of", len(todo), round(time.time() - t0), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(E.OUT / ("bcs_error_rates_smoke.csv" if a.smoke else "bcs_error_rates_30runs.csv"), index=False)
    out = {"design": {"T": T, "n_runs": N_RUNS, "K": KS, "ctr": CTRS, "instances_per_cell": REPS,
                      "conditions": CONDS, "n_boot": N_BOOT, "settings": int(len(df))} | E.provenance(),
           "point_gate": rates(df, "certified_point", "faithful"),
           "lower_bound_gate": rates(df, "certified_lb", "faithful"),
           "point_gate_best_label": rates(df, "certified_point", "best_agrees"),
           "lower_bound_gate_best_label": rates(df, "certified_lb", "best_agrees"),
           "by_condition": {c: {"settings": int(len(g)), "faithful_share": float(g.faithful.mean()),
                                "certified_point_share": float(g.certified_point.mean()),
                                "certified_lb_share": float(g.certified_lb.mean()),
                                "mean_rho_shuffle": float(g.rho_shuffle.mean()),
                                "mean_rho_replay_vs_online": float(g.rho_replay_vs_online.mean())}
                            for c, g in df.groupby("condition")},
           "seconds": round(time.time() - t0)}
    E.write_json(out, E.OUT / ("bcs_error_rates_smoke.json" if a.smoke else "bcs_error_rates_30runs.json"))
    print(json.dumps({k: out[k] for k in ("point_gate", "lower_bound_gate")}, indent=1))


if __name__ == "__main__":
    main()
