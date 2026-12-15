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
full log or the folder of the Fix 1 to 5 cleaned cache, clean_random.npz). Outputs: results/s6_slate_<tag>.json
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


def slates_block(policy, rng, s, n, t, B):
    """B slates drawn from the policy's current state (the state changes only on an
    accepted row, so every row up to the next acceptance sees the same state)."""
    if policy == "B0_Random":
        return np.argsort(rng.random((B, A)), axis=1)[:, :K]
    mean = s / np.maximum(n, 1)
    if policy == "B3_TS":
        idx = rng.beta(1 + s, 1 + n - s, size=(B, A))
    elif policy == "B2_UCB1":
        u = np.where(n == 0, np.inf, mean + np.sqrt(2 * np.log(max(t, 2)) / np.maximum(n, 1)))
        return np.repeat(np.argsort(-u, kind="stable")[:K][None], B, axis=0)
    else:
        idx = mean[None] + 1e-9 * rng.random((B, A))
    order = np.argsort(-idx, axis=1, kind="stable")[:, :K]
    if policy == "B1_EpsGreedy":
        # each slot is replaced with probability 0.1 by an item outside the greedy slate;
        # replacements in one slate are distinct
        rep = rng.random((B, K)) < 0.1
        rows = np.where(rep.any(axis=1))[0]
        for r_ in rows:
            cand = np.setdiff1d(np.arange(A), order[r_])
            new = rng.choice(cand, int(rep[r_].sum()), replace=False)
            order[r_, rep[r_]] = new
    return order


def replay(fb, policy, seed, aware=True, block=None):
    """Replay of the permuted uniform log, processed in blocks: slates for a block are drawn
    from the current state, the first accepted row updates the state, and the block
    restarts after it. Equivalent in distribution to the row-by-row loop below and
    fast enough for the full log (1.37 million rows)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(fb["n_rounds"])
    act, pos_, rew = fb["action"][perm], fb["position"][perm], fb["reward"][perm]
    s, n = np.zeros(A), np.zeros(A)
    clicks = acc = 0; i = 0; N = perm.size
    block = block or (128 if aware else 48)          # about 1.6 times the expected gap between acceptances
    while i < N:
        B = min(block, N - i)
        sl = slates_block(policy, rng, s, n, acc + 1, B)
        it, ps_ = act[i:i + B], pos_[i:i + B]
        hit = (sl[np.arange(B), ps_] == it) if aware else (sl == it[:, None]).any(axis=1)
        h = np.flatnonzero(hit)
        if h.size == 0:
            i += B; continue
        j = h[0]; item = it[j]; r = rew[i + j]
        acc += 1; clicks += r; s[item] += r; n[item] += 1
        i += j + 1
    return clicks / max(acc, 1), acc


def replay_rowwise(fb, policy, seed, aware=True):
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
    ap.add_argument("--blind-runs", type=int, default=None, help="runs of the position-blind diagnostic (default: --runs)")
    a = ap.parse_args(); tag = "sample" if a.obd == DEFAULT_OBD else "full"
    _, fb = load(a.obd, "random")
    pos_ctr = {int(p): float(fb["reward"][fb["position"] == p].mean()) for p in range(K)}
    res = {}
    ck = E.OUT / f"s6_slate_{tag}_partial.json"                 # resumable: one entry per (policy, mode, run)
    part = json.loads(ck.read_text()) if ck.exists() else {}
    for p in POLICIES:
        for mode, aware in (("aware", True), ("blind", False)):
            for i in range(a.runs if aware else (a.blind_runs or a.runs)):
                key = f"{p}|{mode}|{i}"
                if key not in part:
                    part[key] = list(replay(fb, p, E.SEED_TABLE[i], aware))
                    ck.write_text(json.dumps(part))
        get = lambda m, j: [part[f"{p}|{m}|{i}"][j] for i in range(a.runs if m == "aware" else (a.blind_runs or a.runs))]
        res[p] = {"ctr_aware": get("aware", 0), "accepted_aware": get("aware", 1),
                  "ctr_blind": get("blind", 0), "accepted_blind": get("blind", 1)}
        print(p, np.mean(res[p]["ctr_aware"]), np.mean(res[p]["accepted_aware"]), np.mean(res[p]["ctr_blind"]), flush=True)
    summ = {}
    for p, v in res.items():
        d = np.array(v["ctr_aware"]) - np.array(res["B0_Random"]["ctr_aware"])
        summ[p] = {"ctr_aware_mean": float(np.mean(v["ctr_aware"])), "accepted_aware_mean": float(np.mean(v["accepted_aware"])),
                   "ctr_blind_mean": float(np.mean(v["ctr_blind"])), "accepted_blind_mean": float(np.mean(v["accepted_blind"])),
                   "wilcoxon_p_vs_B0_aware": None if p == "B0_Random" or np.allclose(d, 0) else float(stats.wilcoxon(d).pvalue)}
    ps_ = {p: v["wilcoxon_p_vs_B0_aware"] for p, v in summ.items() if v["wilcoxon_p_vs_B0_aware"] is not None}
    order = sorted(ps_, key=ps_.get); stop = False
    for j, p in enumerate(order):                     # Holm across the comparisons with B0
        sig = (not stop) and ps_[p] <= 0.05 / (len(order) - j); stop = stop or not sig
        summ[p]["significant_vs_B0_holm"] = bool(sig)
        summ[p]["direction_vs_B0"] = "higher" if summ[p]["ctr_aware_mean"] > summ["B0_Random"]["ctr_aware_mean"] else "lower"
    rank_aware = sorted(summ, key=lambda p: -summ[p]["ctr_aware_mean"]); rank_blind = sorted(summ, key=lambda p: -summ[p]["ctr_blind_mean"])
    out = {"tag": tag, "rows": int(fb["n_rounds"]), "clicks": int(fb["reward"].sum()), "ctr_by_position": pos_ctr,
           "summary": summ, "ranking_aware": rank_aware, "ranking_blind": rank_blind,
           "kendall_tau_aware_vs_blind": float(stats.kendalltau([rank_aware.index(p) for p in POLICIES], [rank_blind.index(p) for p in POLICIES]).statistic),
           "runs": res, "provenance": E.provenance()}
    E.write_json(out, E.OUT / f"s6_slate_{tag}.json")
    print(json.dumps({k: v for k, v in out.items() if k not in ("runs", "provenance")}, indent=1))


if __name__ == "__main__":
    main()
