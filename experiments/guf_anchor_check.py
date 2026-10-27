"""guf_anchor_check.py (release 1.4.0): the GUF default w1 = 0.6 is the SLR share of studies
with cumulative regret as the primary metric, 145 of 234 = 62.0%, rounded down to one decimal.
This checks that the exact anchor w1 = 0.62 (w2 = w3 = 0.19) gives the same ranking as the
default in every setting of Table 4.10, and records both.
Input: results/tables/table_4_14a_pareto.csv. Output: results/guf_anchor_check.json"""
import json
import pandas as pd
import exp_common as E
from mab_benchmark.analysis import guf

P = pd.read_csv(E.OUT / "tables" / "table_4_14a_pareto.csv")
out = {"anchor": {"studies_regret_primary": 145, "studies": 234, "share": round(145 / 234, 4)}, "settings": {}}
for st, d in P.groupby("setting"):
    pts = {r.algorithm: (r.NCR, r["L (0.5 ms)"], r.V_bw) for _, r in d.iterrows()}
    sw = guf.weight_sweep(pts, (0.6, round(145 / 234, 2)))["by_w1"]
    r60, r62 = sw[0.6]["ranking"], sw[0.62]["ranking"]
    out["settings"][st] = {"ranking_w1_0.60": r60, "ranking_w1_0.62": r62, "identical": r60 == r62}
out["all_identical"] = all(v["identical"] for v in out["settings"].values())
out["provenance"] = E.provenance()
E.write_json(out, E.OUT / "guf_anchor_check.json")
print(out["all_identical"])
