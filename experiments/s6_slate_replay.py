"""s6_slate_replay.py (release 1.4.0): setting S6, a ranked-list (slate) setting on the
multi-position Open Bandit Dataset log, with position-aware replay.

The OBD shows three items per impression (positions 1 to 3, here 0 to 2) out of 80. In
the uniform-random log every row records one (position, item, click). A slate policy
proposes an ordered list of K = 3 distinct items each round.
  position-aware replay : a logged row is accepted when the policy's item AT THE LOGGED
                          POSITION equals the logged item (Li et al., 2011, applied per
                          position); the policy learns and is scored only on accepted rows.
  position-blind replay : accepted when the logged item is anywhere in the slate; this
                          credits an item shown at position 1 with a click earned at
                          position 3, and is reported only to measure the bias it adds.
Policies (all learn by replay): B0 uniform slates, B1 epsilon-greedy (eps = 0.1),
B2 UCB1, B3 Thompson sampling, B5 Greedy; each ranks items by its index and fills the
slate top-down. 30 runs; run i permutes the log with SEED_TABLE[i].
Inputs: the OBD random/all log (the bundled 10,000-row sample by default, --obd for the
full log). Outputs: results/s6_slate_<tag>.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

import exp_common as E
from h4_ned_ers import DEFAULT_OBD, load, A, K

POLICIES = ["B0_Random", "B1_EpsGreedy", "B2_UCB1", "B3_TS", "B5_Greedy"]


def slate(policy, rng, s, n, t):
    if policy == "B0_Random":
        return rng.choice(A, K, replace=False)
    mean = s / np.maximum(n, 1)
    if policy == "B3_TS":
        idx = rng.beta(1 + s, 1 + n - s)
    elif policy == "B2_UCB1":
        idx = np.where(n == 0, np.inf, mean + np.sqrt(2 * np.log(max(t, 2)) / np.maximum(n, 1)))
    else:
        idx = mean + 1e-9 * rng.random(A)
    order = np.argsort(-idx, kind="stable")[:K]
    if policy == "B1_EpsGreedy":
        for k in range(K):
            if rng.random() < 0.1:
                cand = np.setdiff1d(np.arange(A), order); order[k] = rng.choice(cand)
    return order


def replay(fb, policy, seed, aware=True):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(fb["n_rounds"])
    s, n = np.zeros(A), np.zeros(A)
    clicks = acc = t = 0
    for i in perm:
        t += 1
        sl = slate(policy, rng, s, n, acc + 1)
        item, pos, r = fb["action"][i], fb["position"][i], fb["reward"][i]
        hit = (sl[pos] == item) if aware else (item in sl)
        if hit:
            acc += 1; clicks += r; s[item] += r; n[item] += 1
    return clicks / max(acc, 1), acc


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--obd", type=Path, default=DEFAULT_OBD); ap.add_argument("--runs", type=int, default=30)
    a = ap.parse_args(); tag = "sample" if a.obd == DEFAULT_OBD else "full"
    _, fb = load(a.obd, "random")
    pos_ctr = {int(p): float(fb["reward"][fb["position"] == p].mean()) for p in range(K)}
    res = {}
    for p in POLICIES:
        aw = [replay(fb, p, E.SEED_TABLE[i], True) for i in range(a.runs)]
        bl = [replay(fb, p, E.SEED_TABLE[i], False) for i in range(a.runs)]
        res[p] = {"ctr_aware": [x[0] for x in aw], "accepted_aware": [x[1] for x in aw],
                  "ctr_blind": [x[0] for x in bl], "accepted_blind": [x[1] for x in bl]}
        print(p, np.mean(res[p]["ctr_aware"]), np.mean(res[p]["accepted_aware"]), np.mean(res[p]["ctr_blind"]), flush=True)
    summ = {}
    for p, v in res.items():
        d = np.array(v["ctr_aware"]) - np.array(res["B0_Random"]["ctr_aware"])
        summ[p] = {"ctr_aware_mean": float(np.mean(v["ctr_aware"])), "accepted_aware_mean": float(np.mean(v["accepted_aware"])),
                   "ctr_blind_mean": float(np.mean(v["ctr_blind"])), "accepted_blind_mean": float(np.mean(v["accepted_blind"])),
                   "wilcoxon_p_vs_B0_aware": None if p == "B0_Random" or np.allclose(d, 0) else float(stats.wilcoxon(d).pvalue)}
    rank_aware = sorted(summ, key=lambda p: -summ[p]["ctr_aware_mean"]); rank_blind = sorted(summ, key=lambda p: -summ[p]["ctr_blind_mean"])
    out = {"tag": tag, "rows": int(fb["n_rounds"]), "clicks": int(fb["reward"].sum()), "ctr_by_position": pos_ctr,
           "summary": summ, "ranking_aware": rank_aware, "ranking_blind": rank_blind,
           "kendall_tau_aware_vs_blind": float(stats.kendalltau([rank_aware.index(p) for p in POLICIES], [rank_blind.index(p) for p in POLICIES]).statistic),
           "runs": res, "provenance": E.provenance()}
    E.write_json(out, E.OUT / f"s6_slate_{tag}.json")
    print(json.dumps({k: v for k, v in out.items() if k not in ("runs", "provenance")}, indent=1))


if __name__ == "__main__":
    main()
