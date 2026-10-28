"""greedy_vs_explorers.py (release 1.4.0): the greedy baseline against the best exploring
baseline in every synthetic cell (Chapter Four, Table 4.22).

For each of the 21 cells: the algorithms of the cell (exp_common.algs_for, without the
duplicate BernoulliTS_uniform), the greedy reference (B5 Greedy; B5L greedy linear on S4),
the exploring algorithm with the lowest mean regret (B1, B2, B3, FG-TS, and B4 LinUCB on S4),
the paired Wilcoxon signed-rank test of greedy against that explorer, Holm correction across the
21 greedy-versus-best-explorer comparisons (one per cell; column holm_significant, the verdict),
Cohen's d (greedy minus explorer, pooled SD), and, for transparency, the verdict under Holm
across all algorithm pairs within the cell (column holm_within_cell).
Input: results/raw/. Output: results/tables/table_greedy_vs_best_explorer.csv
"""
import numpy as np
import pandas as pd

import exp_common as E
from mab_benchmark import StatisticalAnalyser

EXPLORERS = ("B1_EpsGreedy", "B2_UCB1", "B3_TS", "FG-TS", "B4_LinUCB")


def main():
    rows = []
    for cell in E.CELLS:
        names = [a for a in E.algs_for(cell) if a != "BernoulliTS_uniform"]
        res = {a: np.load(E.RAW / f"{cell}__{a}.npy").astype(float) for a in names}
        greedy = "B5L_GreedyLinear" if "B5L_GreedyLinear" in res else "B5_Greedy"
        expl = min((a for a in names if a in EXPLORERS), key=lambda a: res[a].mean())
        rep = StatisticalAnalyser().analyse(res)
        k = (greedy, expl) if (greedy, expl) in rep["pairwise"] else (expl, greedy)
        pw, es = rep["pairwise"][k], rep["effect_sizes"][k]
        g, x = res[greedy], res[expl]
        d = (g.mean() - x.mean()) / np.sqrt(((g.size - 1) * g.var(ddof=1) + (x.size - 1) * x.var(ddof=1)) / (g.size + x.size - 2))
        rank = sorted(names, key=lambda a: res[a].mean()).index(greedy) + 1
        rows.append({"cell": cell, "greedy": greedy, "greedy_mean": res[greedy].mean(), "greedy_sd": res[greedy].std(ddof=1),
                     "greedy_rank": rank, "n_algs": len(names), "best_explorer": expl, "best_explorer_mean": res[expl].mean(),
                     "p_wilcoxon": pw["p_raw"], "cohens_d": d, "context_free_greedy_mean": res["B5_Greedy"].mean(),
                     "holm_within_cell": bool(pw["significant"])})
    df = pd.DataFrame(rows)
    p = df.p_wilcoxon.to_numpy(); sig = np.zeros(p.size, bool); stop = False
    for j, i in enumerate(np.argsort(p)):                       # Holm across the 21 cells
        s_ = (not stop) and p[i] <= 0.05 / (p.size - j); stop = stop or not s_; sig[i] = s_
    df.insert(df.columns.get_loc("holm_within_cell"), "holm_significant", sig)
    df["verdict"] = np.where(~sig, "no significant difference",
                             np.where(df.greedy_mean < df.best_explorer_mean, "greedy better", "greedy worse"))
    df.to_csv(E.TAB / "table_greedy_vs_best_explorer.csv", index=False)
    print(df[["cell", "greedy", "best_explorer", "verdict"]].to_string(index=False))
    print(df.verdict.value_counts().to_dict())


if __name__ == "__main__":
    main()
