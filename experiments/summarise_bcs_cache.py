"""Summarise false-pass / false-fail rates of the BCS gate from a cache directory.
Usage: python summarise_bcs_cache.py <cache_dir> [K]"""
import glob, json, sys
import numpy as np, pandas as pd


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n; d = 1 + z * z / n
    c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round((c - h) / d, 2), round((c + h) / d, 2))


def rates(df, gate, label="faithful"):
    un = df[~df[label]]; fa = df[df[label]]
    fp = int(un[gate].sum()); ff = int((~fa[gate]).sum())
    return dict(fp=fp, fp_n=len(un), fp_rate=round(fp / len(un), 2) if len(un) else None, fp_ci=wilson(fp, len(un)),
                ff=ff, ff_n=len(fa), ff_rate=round(ff / len(fa), 2) if len(fa) else None, ff_ci=wilson(ff, len(fa)))


rows = []
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    rows += json.load(open(f))
df = pd.DataFrame(rows)
if len(sys.argv) > 2:
    df = df[df.K == int(sys.argv[2])]
print("instances", df.groupby(["K", "ctr", "instance"]).ngroups, "settings", len(df))
print("point", rates(df, "certified_point"))
print("lower", rates(df, "certified_lb"))
for c, g in df.groupby("condition"):
    print(c, len(g), round(g.faithful.mean(), 2), round(g.rho_replay_vs_online.mean(), 2), round(g.rho_shuffle.mean(), 2),
          round(g.certified_point.mean(), 2), round(g.certified_lb.mean(), 2))
