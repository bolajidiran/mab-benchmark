"""kuairec_bcs_lower_bound.py (release 1.4.0): bootstrap lower bound of the BCS of the
KuaiRec replays (Table 4.17) under the lower-bound gate (A1). Tier 1 is the ONLINE
regret ranking (the truth), Tier 2 the replay CTR ranking; c2 and c3 are held at their
measured values (p_ind = 0.9997, c3 from K = 80 and the horizon). Starved algorithms
(UCB1 in BURSTY) are kept, as in Table 4.17. 5,000 resamples of the 30 runs per algorithm.
Output: results/kuairec_bcs_lower_bound.json"""
import json
import numpy as np, pandas as pd
from scipy import stats
import exp_common as E
from mab_benchmark.analysis.guf import bcs_gate

d = pd.read_csv(E.OUT / "kuairec_bias_runs.csv")
j = json.loads((E.OUT / "kuairec_bias.json").read_text())
ALGS = sorted(d.algorithm.unique())
get = lambda cond, col: {a: d[(d.condition == cond) & (d.algorithm == a)][col].to_numpy() for a in ALGS}
reg, iid, bur, shu = get("ONLINE", "regret"), get("IID", "ctr"), get("BURSTY", "ctr"), get("SHUFFLED", "ctr")
C2, C3 = 1.0, 0.7326

def score(rg, t2, sh=None):
    rho = stats.spearmanr([np.mean(rg[a]) for a in ALGS], [-np.mean(t2[a]) for a in ALGS]).statistic
    c1 = min(1, max(0, rho / 0.7))
    if sh is None:
        return (c1 + C2 + C3) / 3
    rs = stats.spearmanr([np.mean(t2[a]) for a in ALGS], [np.mean(sh[a]) for a in ALGS]).statistic
    return (c1 + C2 + C3 + min(1, max(0, rs / 0.7))) / 4

rng = np.random.default_rng(20261027)
pick = lambda x: {a: v[rng.integers(0, v.size, v.size)] for a, v in x.items()}
out = {}
for name, args in {"IID": (iid, None), "BURSTY": (bur, shu)}.items():
    pt = score(reg, *args)
    bs = np.array([score(pick(reg), pick(args[0]), None if args[1] is None else pick(args[1])) for _ in range(5000)])
    lb = float(np.percentile(bs, 5))
    out[name] = {"point": round(float(pt), 4), "lower_bound_5pct": round(lb, 4), "P(>=0.9)": float((bs >= 0.9).mean()),
                 "gate": bcs_gate(pt, lower_bound=lb)}
out["provenance"] = E.provenance()
E.write_json(out, E.OUT / "kuairec_bcs_lower_bound.json")
print(json.dumps({k: v for k, v in out.items() if k != "provenance"}, indent=1))
