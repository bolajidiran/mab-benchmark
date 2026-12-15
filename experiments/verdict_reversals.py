"""Verdict reversals under protocol choices (release 1.4.0).

Uses the stored 30-run results of the synthetic suite (results/raw) to ask the
question that published comparisons cannot answer on their own: for the same
pair of algorithms, how often does the verdict flip when only the setting, the
horizon, or the number of runs changes?

Protocol verdict per cell: paired Wilcoxon signed-rank test on the 30 common
seeds, Holm-Bonferroni across all C(N,2) pairs of the algorithms in that cell,
alpha = 0.05 (the same rule as mab_benchmark.analysis.statistics).

Run-count experiment: for n in {1, 3, 5, 10}, draw 2,000 random subsets of n
common seeds, record the "reported winner" (lower mean regret) and, for n >= 5,
whether an unadjusted paired t-test at 0.05 would let a paper claim a
significant win. Compare with the protocol verdict.

Outputs: results/verdict_reversals.csv, results/verdict_reversals_runs.csv,
results/verdict_reversals.json
"""
import glob, json, os, itertools
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("MAB_RESULTS_DIR", os.path.join(HERE, "results"))
RAW = os.path.join(OUT, "raw")
PAIRS = [("B3_TS", "B2_UCB1"), ("B1_EpsGreedy", "B2_UCB1"), ("B3_TS", "B1_EpsGreedy"),
         ("B5_Greedy", "B3_TS"), ("B5_Greedy", "B1_EpsGreedy"), ("FG-TS", "B3_TS"),
         ("B4_LinUCB", "B1_EpsGreedy"), ("B4_LinUCB", "B5L_GreedyLinear")]
LABEL = {"B3_TS": "TS", "B2_UCB1": "UCB1", "B1_EpsGreedy": "e-greedy", "B5_Greedy": "Greedy",
         "FG-TS": "FG-TS", "B4_LinUCB": "LinUCB", "B5L_GreedyLinear": "Greedy-linear"}
NS = [1, 3, 5, 10]
B = 2000


def load():
    cells = {}
    for f in sorted(glob.glob(os.path.join(RAW, "*.npy"))):
        cell, alg = os.path.basename(f)[:-4].split("__")
        cells.setdefault(cell, {})[alg] = np.load(f).astype(float)
    return cells


def protocol_verdicts(res, alpha=0.05):
    names = sorted(res)
    pairs = list(itertools.combinations(names, 2))
    raw = {}
    for a, b in pairs:
        d = res[a] - res[b]
        raw[(a, b)] = 1.0 if np.all(d == 0) else float(stats.wilcoxon(res[a], res[b]).pvalue)
    out, stop, m = {}, False, len(pairs)
    for j, pr in enumerate(sorted(pairs, key=lambda p: raw[p])):
        sig = (not stop) and raw[pr] <= alpha / (m - j)
        stop = stop or not sig
        a, b = pr
        win = (a if res[a].mean() < res[b].mean() else b) if sig else None
        out[pr] = out[(b, a)] = dict(p=raw[pr], sig=sig, winner=win)
    return out


def parse(cell):
    p = cell.split("_")
    s = p[0]
    K = int([x for x in p if x.startswith("K")][0][1:])
    T = int([x for x in p if x.startswith("T")][0][1:])
    return s, K, T


def main():
    rng = np.random.default_rng(20261027)
    cells = load()
    rows, runrows = [], []
    for cell, res in cells.items():
        v = protocol_verdicts(res)
        s, K, T = parse(cell)
        n_runs = min(len(x) for x in res.values())
        for a, b in PAIRS:
            if a not in res or b not in res:
                continue
            pv = v[(a, b)]
            verdict = "ns" if not pv["sig"] else ("A" if pv["winner"] == a else "B")
            rows.append(dict(pair=f"{LABEL[a]} vs {LABEL[b]}", cell=cell, setting=s, K=K, T=T,
                             mean_A=float(res[a].mean()), mean_B=float(res[b].mean()),
                             p_wilcoxon=pv["p"], verdict=verdict))
            for n in NS:
                idx = np.array([rng.choice(n_runs, n, replace=False) for _ in range(B)])
                da = res[a][idx].mean(1) - res[b][idx].mean(1)
                rep = np.where(da < 0, "A", np.where(da > 0, "B", "tie"))
                claim = np.full(B, "none", dtype=object)
                if n >= 5:
                    t, p = stats.ttest_rel(res[a][idx], res[b][idx], axis=1)
                    claim = np.where(p < 0.05, np.where(da < 0, "A", "B"), "none")
                r = dict(pair=f"{LABEL[a]} vs {LABEL[b]}", cell=cell, n=n, verdict=verdict,
                         p_report_A=float(np.mean(rep == "A")), p_report_B=float(np.mean(rep == "B")))
                if verdict in ("A", "B"):
                    opp = "B" if verdict == "A" else "A"
                    r["p_reported_winner_reversed"] = float(np.mean(rep == opp))
                    r["p_sig_claim_reversed"] = float(np.mean(claim == opp)) if n >= 5 else None
                else:
                    r["p_reported_winner_reversed"] = None
                    r["p_sig_claim_spurious"] = float(np.mean(claim != "none")) if n >= 5 else None
                runrows.append(r)

    import csv
    with open(os.path.join(OUT, "verdict_reversals.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    keys = sorted({k for r in runrows for k in r}, key=lambda k: list(runrows[0]).index(k) if k in runrows[0] else 99)
    with open(os.path.join(OUT, "verdict_reversals_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(runrows)

    summ = {}
    for pair in sorted({r["pair"] for r in rows}):
        rr = [r for r in rows if r["pair"] == pair]
        sig = [r for r in rr if r["verdict"] != "ns"]
        nA = sum(r["verdict"] == "A" for r in sig); nB = sum(r["verdict"] == "B" for r in sig)
        pairs_opp = nA * nB; pairs_all = len(sig) * (len(sig) - 1) // 2
        by_setting = {}
        for r in rr:
            by_setting.setdefault(r["setting"], {"A": 0, "B": 0, "ns": 0})[r["verdict"]] += 1
        # horizon flips: same setting and K, different T
        flips = []
        for (s, K), grp in itertools.groupby(sorted(rr, key=lambda r: (r["setting"], r["K"], r["T"])), key=lambda r: (r["setting"], r["K"])):
            g = [r for r in grp if r["verdict"] != "ns"]
            if len({r["verdict"] for r in g}) > 1:
                flips.append(f"{s} K={K}: " + ", ".join(f"T={r['T']}:{r['verdict']}" for r in g))
        runs = {}
        for n in NS:
            q = [r for r in runrows if r["pair"] == pair and r["n"] == n and r["p_reported_winner_reversed"] is not None]
            runs[n] = dict(mean_p_reported_reversed=float(np.mean([r["p_reported_winner_reversed"] for r in q])) if q else None,
                           mean_p_sig_claim_reversed=(float(np.mean([r["p_sig_claim_reversed"] for r in q])) if q and n >= 5 else None),
                           cells_with_sig_verdict=len(q))
            q0 = [r for r in runrows if r["pair"] == pair and r["n"] == n and r["verdict"] == "ns" and n >= 5]
            runs[n]["mean_p_spurious_sig_claim_when_ns"] = float(np.mean([r["p_sig_claim_spurious"] for r in q0])) if q0 else None
        summ[pair] = dict(cells=len(rr), sig=len(sig), A_wins=nA, B_wins=nB, ns=len(rr) - len(sig),
                          reversal_rate_between_sig_cells=(pairs_opp / pairs_all if pairs_all else None),
                          by_setting=by_setting, horizon_flips=flips, run_count=runs)
    json.dump(summ, open(os.path.join(OUT, "verdict_reversals.json"), "w"), indent=1)
    for k, v in summ.items():
        print(k, {x: v[x] for x in ("cells", "A_wins", "B_wins", "ns", "reversal_rate_between_sig_cells")})
        print("   by setting", v["by_setting"]); print("   horizon flips", v["horizon_flips"])
        print("   runs", {n: (None if r["mean_p_reported_reversed"] is None else round(r["mean_p_reported_reversed"], 3),
                          None if r["mean_p_sig_claim_reversed"] is None else round(r["mean_p_sig_claim_reversed"], 3),
                          None if r["mean_p_spurious_sig_claim_when_ns"] is None else round(r["mean_p_spurious_sig_claim_when_ns"], 3)) for n, r in v["run_count"].items()})


if __name__ == "__main__":
    main()
