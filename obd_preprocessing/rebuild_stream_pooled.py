"""Rebuild cache/stream_pooled.npz from the cleaned caches exactly as step 2 does (the
pooled part only), for machines that hold clean_random.npz and clean_bts.npz but not
the pooled cache."""
import numpy as np
import common as C
logs = {p: dict(np.load(C.CACHE_DIR / f"clean_{p}.npz")) for p in C.POLICIES}
parts = [(s, p, np.arange(logs[p]["ts"].size), logs[p]) for s, p in enumerate(C.POLICIES)]
ts = np.concatenate([d["ts"][r] for _, _, r, d in parts]); order = np.argsort(ts, kind="stable")
cat = lambda key: np.concatenate([d[key][r] for _, _, r, d in parts])[order]
source = np.concatenate([np.full(r.size, s, np.int8) for s, _, r, _ in parts])[order]
new_index = np.empty(order.size, np.int64); new_index[order] = np.arange(order.size)
aff_r, aff_i, aff_v, base = [], [], [], 0
for s, pol, r, d in parts:
    local = np.full(d["ts"].size, -1, np.int64); local[r] = np.arange(r.size) + base
    m = local[d["aff_row"]] >= 0
    aff_r.append(new_index[local[d["aff_row"][m]]]); aff_i.append(d["aff_item"][m]); aff_v.append(d["aff_val"][m]); base += r.size
aff_r = np.concatenate(aff_r); srt = np.argsort(aff_r, kind="stable")
out = dict(ts=ts[order], item=cat("item"), pos=cat("pos"), click=cat("click"), pscore=cat("pscore"), user=cat("user"),
           source=source, aff_row=aff_r[srt], aff_item=np.concatenate(aff_i)[srt], aff_val=np.concatenate(aff_v)[srt])
assert np.all(np.diff(out["ts"]) >= 0)
np.savez(C.CACHE_DIR / "stream_pooled.npz", **out)
print("rows", order.size, "random rows", int((source == 0).sum()))
