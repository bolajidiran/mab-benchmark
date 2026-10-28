"""h4_ned_ers.py (release 1.4.0): the two measurements that test H4 on S4.

H4a (ecosystem term). NED and its components for five policies on the Open Bandit
catalogue (A = 80 items, K = 3 positions), by Monte Carlo roll-outs at horizons
T = 10, 100 and 1,000 (pre-registered reporting horizon T = 1,000):
  B0 uniform random; production Bernoulli TS (ZOZOTOWN prior, frozen, as logged);
  IPW-learner (obp IPWLearner, logistic regression, trained on the uniform log);
  annealed epsilon (uniform with probability t^-1/2, IPW-learner otherwise);
  online Thompson sampling learned by replay on the uniform log.
H4b (estimator gate). ERS of eight estimators of the production policy's value from
the uniform-random log (IPW, SNIPW, DM, DR, SNDR, Switch-DR, DRos, replayer), against
the on-policy value of the production policy (mean click of its own log); target
effect Delta_target = V_bts / V_random - 1 measured on the same logs.

Data: --obd DIR with random/all/all.csv and bts/all/all.csv (+ item_context.csv), the
layout of the Open Bandit Dataset. With the full dataset the outputs are tagged "full";
with the 10,000-row sample shipped with the Open Bandit Pipeline they are tagged
"sample" and must not be read as full-dataset results.
Outputs: results/h4/trajectory_metrics_<tag>.csv, full_estimator_quality_<tag>.csv,
results/h4/full_results_<tag>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import exp_common as E
from mab_benchmark.analysis import ned as NED
from mab_benchmark.analysis import ers as ERS
from mab_benchmark.analysis import ope as OPE
from mab_benchmark.analysis.guf import EXTENDED_WEIGHTS

OBP_SRC = E.REPO / "third_party" / "ope-ts-recsys-2025"      # MIT; vendored, includes obp and the OBD sample
DEFAULT_OBD = OBP_SRC / "obd"                                # the 10,000-row sample (tag "sample")
FULL_OBD = E.REPO / "obd_preprocessing" / "cache"            # clean_random.npz, clean_bts.npz (tag "full")
A, K = 80, 3
HORIZONS = (10, 100, 1000)
import os
N_ROLL, SEEDS_NED = int(os.environ.get("H4_NROLL", 200)), (0, 1, 2, 3, 4)


def load(obd: Path, policy: str):
    """Read one log of the Open Bandit Dataset layout directly (obp's loader does not
    run on pandas 3). Positions are 1..3 in the files and 0..2 here; the context is the
    one-hot encoding of the four user features, as in obp."""
    sys.path.insert(0, str(OBP_SRC))
    cache = obd / f"clean_{policy}.npz"
    if cache.exists():
        # the Fix 1 to 5 cleaned cache of obd_preprocessing (duplicates removed, time order
        # checked), the data of Chapter Four; positions are 1..3 in the cache
        z = np.load(cache)
        fb = {"n_rounds": int(z["item"].size), "action": z["item"].astype(int), "position": z["pos"].astype(int) - 1,
              "reward": z["click"].astype(float), "pscore": z["pscore"].astype(float), "context": None}
        if policy == "random":
            u = z["user"].astype(int)
            fb["context"] = np.concatenate([np.eye(u[:, j].max() + 1)[u[:, j]] for j in range(u.shape[1])], axis=1)
        return None, fb
    d = pd.read_csv(obd / policy / "all" / "all.csv", index_col=0)
    ctx = pd.get_dummies(d[[f"user_feature_{i}" for i in range(4)]].astype(str)).to_numpy(float)
    fb = {"n_rounds": len(d), "action": d.item_id.to_numpy(int), "position": d.position.to_numpy(int) - 1,
          "reward": d.click.to_numpy(float), "pscore": d.propensity_score.to_numpy(float), "context": ctx}
    return None, fb


def bts_policy(seed):
    from obp.policy import BernoulliTS
    return BernoulliTS(n_actions=A, len_list=K, is_zozotown_prior=True, campaign="all", random_state=seed)


def uniform_slates(rng, T):
    return np.array([rng.choice(A, K, replace=False) for _ in range(T)])


def rollout_stationary(sampler, T):
    return np.array([sampler() for _ in range(T)])


def online_ts_replay(fb, rng, T):
    """Bernoulli TS with uniform priors, learning by replay on the uniform log: every
    logged row is a round in which the policy places a slate (its exposure); it learns
    only when the logged item sits in its slate at the logged position."""
    a_, b_ = np.ones(A), np.ones(A)
    order = rng.permutation(fb["n_rounds"])
    out = np.empty((T, K), int)
    for t in range(T):
        i = order[t % order.size]
        s = np.argsort(-rng.beta(a_, b_))[:K]
        out[t] = s
        k = fb["position"][i]; item = fb["action"][i]
        if s[k] == item:
            r = fb["reward"][i]; a_[item] += r; b_[item] += 1 - r
    return out


def ipw_learner(fb_rand, seed):
    from obp.policy import IPWLearner
    from sklearn.linear_model import LogisticRegression
    pol = IPWLearner(n_actions=A, len_list=K, base_classifier=LogisticRegression(C=100, max_iter=1000, random_state=seed))
    pol.fit(context=fb_rand["context"], action=fb_rand["action"], reward=fb_rand["reward"],
            pscore=fb_rand["pscore"], position=fb_rand["position"])
    return pol


def h4a(fb_rand, out_dir, tag):
    rows = []
    learner = ipw_learner(fb_rand, 0)
    ctx = fb_rand["context"]
    uniq, inv = np.unique(ctx, axis=0, return_inverse=True)            # at most 2,400 user profiles on OBD
    ipw_slates = learner.predict(context=uniq).argmax(axis=1)[np.asarray(inv).ravel()]   # (n, K): item per position
    for seed in SEEDS_NED:
        rng = np.random.default_rng(seed)
        bts = bts_policy(seed)
        for T in HORIZONS:
            trs = {"B0 uniform random": [], "Bernoulli TS (production)": [], "IPW-learner": [],
                   "Annealed epsilon": [], "Online TS (learned by replay)": []}
            for _ in range(N_ROLL):
                trs["B0 uniform random"].append(uniform_slates(rng, T))
                trs["Bernoulli TS (production)"].append(rollout_stationary(bts.select_action, T))
                idx = rng.integers(0, ctx.shape[0], T)
                trs["IPW-learner"].append(ipw_slates[idx])
                eps = np.minimum(1.0, 1.0 / np.sqrt(np.arange(1, T + 1)))
                ann = ipw_slates[idx].copy()
                exp = rng.random(T) < eps
                for t in np.where(exp)[0]:
                    ann[t] = rng.choice(A, K, replace=False)
                trs["Annealed epsilon"].append(ann)
                trs["Online TS (learned by replay)"].append(online_ts_replay(fb_rand, rng, T))
            for pol, tr in trs.items():
                r = NED.ned_rollouts(tr, A, K)
                rows.append({"policy": pol, "seed": seed, "T": T, **r})
        print("NED seed", seed, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"trajectory_metrics_{tag}.csv", index=False)
    agg = df.groupby(["policy", "T"]).agg(reach=("reach", "mean"), D=("D", "mean"), G=("G", "mean"),
                                         NED=("NED", "mean"), NED_sd_across_seeds=("NED", "std"),
                                         drift=("drift", "mean")).reset_index()
    return agg


DELTA_TARGET = 0.428   # pre-registered: the known advantage of the production policy (Chapter Four)


def h4b(fb_rand, fb_bts, out_dir, tag, n_rep=20, n_boot=200):
    V = float(fb_bts["reward"].mean()); V0 = float(fb_rand["reward"].mean())
    delta_target = DELTA_TARGET
    n = fb_rand["n_rounds"]; half = n // 2
    ev = np.arange(half, n)                                              # temporal split: evaluate on the later half
    bts = bts_policy(0)
    ad_full = bts.compute_batch_action_dist(n_rounds=1, n_sim=100_000)[0]  # (A, K), stationary
    r, a, ps, k = fb_rand["reward"][ev], fb_rand["action"][ev], fb_rand["pscore"][ev], fb_rand["position"][ev]
    tabs, fold_all = OPE.item_position_tables(fb_rand["action"], fb_rand["position"], fb_rand["reward"], A, K, seed=0)
    fold = fold_all[ev]
    w_all = ad_full[a, k] / ps
    ess_frac = ERS.kish_ess(w_all) / w_all.size
    names = list(OPE.ESTIMATORS) + ["Replayer"]
    res = {e: {"estimates": [], "lower": [], "upper": []} for e in names}
    lam = None
    for rep in range(n_rep):
        rng = np.random.default_rng(1000 + rep)
        i = rng.integers(0, ev.size, ev.size)
        prep = OPE.prepare_stationary(r[i], a[i], k[i], ps[i], ad_full, tabs, fold[i])   # memory-light, equal to the dense path
        est = OPE.estimate_prepared(*prep, lam_switch=None if lam is None else lam["Switch-DR"],
                                    lam_dros=None if lam is None else lam["DRos"])
        if lam is None:
            lam = est["lambdas"]
        ci = OPE.bootstrap_prepared(*prep, estimators=OPE.ESTIMATORS, n_boot=n_boot, seed=rep,
                                    lam_switch=lam["Switch-DR"], lam_dros=lam["DRos"])
        for e in OPE.ESTIMATORS:
            res[e]["estimates"].append(est["values"][e]); res[e]["lower"].append(ci[e][0]); res[e]["upper"].append(ci[e][1])
        # replayer: accept a round when the target's sampled item at the logged position equals the logged item
        cum = np.cumsum(ad_full / ad_full.sum(axis=0, keepdims=True), axis=0)     # (A, K)
        def replay(idx, g):
            u = g.random(idx.size); kk = k[idx]; samp = np.empty(idx.size, int)
            for pos in range(K):                                   # vectorised inverse-CDF draw per position
                m_ = kk == pos
                samp[m_] = np.minimum(np.searchsorted(cum[:, pos], u[m_]), A - 1)
            m = samp == a[idx]
            return r[idx][m].mean() if m.any() else 0.0
        g = np.random.default_rng(rep)
        val = replay(i, g)
        bs = [replay(i[g.integers(0, i.size, i.size)], g) for _ in range(n_boot)]
        res["Replayer"]["estimates"].append(val); res["Replayer"]["lower"].append(float(np.percentile(bs, 2.5)))
        res["Replayer"]["upper"].append(float(np.percentile(bs, 97.5)))
        print("ERS rep", rep, flush=True)
    scored = ERS.score_estimators(res, V, delta_target, ess_frac)
    lbs = {e: ERS.ers_lower_bound(res[e], V, delta_target, ess_frac, n_boot=2000, seed=0) for e in names}   # A1 for the ERS
    (out_dir / f"ers_replications_{tag}.json").write_text(json.dumps({"V": V, "delta_target": delta_target, "ess_frac": ess_frac,
                                                                   "replications": res}, indent=0))
    rows = [{"estimator": e, "mean_estimate": float(np.mean(res[e]["estimates"])), **{k2: v for k2, v in s.items() if k2 != "binding"},
             "ERS_lower_bound": lbs[e]["ERS_lower_bound"], "status_lower_bound_rule": lbs[e]["status"],
             "binding": s["binding"]} for e, s in scored["estimators"].items()]
    df = pd.DataFrame(rows); df.to_csv(out_dir / f"full_estimator_quality_{tag}.csv", index=False)
    return df, {"V_bts_on_policy": V, "V_random": V0, "delta_target": delta_target, "ratio_in_these_logs": V / V0, "ess_frac": ess_frac,
                "n_eval_rounds": int(ev.size), "eval_clicks": int(r.sum()), "replications": n_rep, "n_boot": n_boot,
                "lambdas": lam, "admissible": scored["admissible"], "binding_counts": scored["binding_counts"]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--obd", default=str(DEFAULT_OBD))
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args(); t0 = time.time()
    obd = Path(args.obd)
    _, fb_rand = load(obd, "random"); _, fb_bts = load(obd, "bts")
    tag = "full" if fb_rand["n_rounds"] > 1_000_000 else "sample"
    out_dir = E.OUT / "h4"; out_dir.mkdir(exist_ok=True)
    est_df, meta = h4b(fb_rand, fb_bts, out_dir, tag, n_rep=args.reps)
    agg = h4a(fb_rand, out_dir, tag)
    at = agg[agg["T"] == 1000].set_index("policy")
    # extended GUF on S4: Gamma_E = w1 NVD + w4 NED with L = V_bw = 0; NVD from the two known on-policy values
    nvd = {"Bernoulli TS (production)": 0.0, "B0 uniform random": 1.0}
    sweep = []
    for w4 in np.round(np.arange(0.0, 1.0001, 0.01), 2):
        w1 = 1 - w4
        g = {p: w1 * nvd[p] + w4 * at.loc[p, "NED"] for p in nvd}
        sweep.append({"w4": float(w4), **g})
    sw = pd.DataFrame(sweep)
    cross = sw[sw["Bernoulli TS (production)"] > sw["B0 uniform random"]].w4.min()
    w = EXTENDED_WEIGHTS
    defaults = {p: (w[0] * nvd[p] + w[3] * at.loc[p, "NED"]) / (w[0] + w[3]) for p in nvd}
    out = {"tag": tag, "rows_random_log": int(fb_rand["n_rounds"]), "rows_bts_log": int(fb_bts["n_rounds"]),
           "h4b": meta, "h4a_T1000": at.reset_index().to_dict("records"),
           "ned_by_horizon": agg.to_dict("records"),
           "extended_guf": {"reversal_w4": None if pd.isna(cross) else float(cross),
                            "at_extended_defaults_renormalised": defaults},
           "seconds": round(time.time() - t0), "provenance": E.provenance()}
    E.write_json(out, out_dir / f"full_results_{tag}.json")
    print(est_df.round(4).to_string()); print(at.round(4).to_string()); print(json.dumps(out["extended_guf"]))


if __name__ == "__main__":
    main()
