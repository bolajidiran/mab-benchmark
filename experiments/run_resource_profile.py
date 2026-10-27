"""run_resource_profile.py (release 1.4.0): bandwidth and memory per decision, so that H2
tests both terms of the CCM, and the regional fairness diagnostic.

For each algorithm and cell: 3 runs x 1,000 rounds. Per round it records
  latency  : wall-clock time of choose_arm + update (ms) WITH tracemalloc running, which
             inflates it; the latency of record stays the one of run_latency.py, and the
             latency column here serves only the injected-violation test;
  payload  : bytes of the recommendation response serialised as JSON, the message a
             server would send to the device ({"round", "item", "policy"}, plus the
             item card when card_kb > 0), converted to KB;
  memory   : peak bytes allocated by Python during choose_arm + update (tracemalloc),
             and the size of the pickled algorithm state at the end of the run.
CCM per regime (2G, 4G, WiFi) with the measured latency AND the measured bandwidth.
Injected-violation test for the bandwidth term: the same responses with an embedded
60 KB item card (an image thumbnail), which breaks the 2G budget (50 KB) only.
Regional fairness diagnostic: dispersion of the CCM (and of the NCR, which does not
depend on the network) across the three regimes, guf.regional_dispersion().
Outputs: results/resource_profile.csv, results/resource_profile.json
"""
from __future__ import annotations

import json
import pickle
import platform
import time
import tracemalloc

import numpy as np
import pandas as pd

import exp_common as E
from mab_benchmark.analysis import guf
from mab_benchmark.runner import run_streams, _make_algorithm

CELLS = ["S1_K10_T10000", "S1_K200_T10000", "S3_K10_T10000", "S4_SYNTHETIC_K50_T10000", "S5_K500_T200"]
N_RUNS, MAX_T, CARD_KB = 3, 1000, 60.0


def profile(cell, alg, card_kb=0.0):
    Env, ekw, rkw = E.CELLS[cell]
    A, akw = E.ALGS[alg]
    ctx_mode = rkw.get("use_context", False); stat = rkw.get("is_stationary", True)
    card = "x" * int(card_kb * 1024)
    lat, bw, mem, state = [], [], [], []
    for i in range(N_RUNS):
        seed = E.SEED_TABLE[i]; rng, aseed = run_streams(seed)
        env = Env(**ekw, seed=seed); np.random.seed(aseed)
        a_o = _make_algorithm(A, env.K, akw, aseed, getattr(env, "context_dim", 0) if ctx_mode else 0)
        for t in range(1, min(env.T, MAX_T) + 1):
            ctx = env.context(t) if ctx_mode else None
            tracemalloc.start(); t0 = time.perf_counter_ns()
            arm = a_o.choose_arm(t, ctx)
            t1 = time.perf_counter_ns()
            r = env.pull(arm, t, rng) if (ctx_mode or not stat) else env.pull(arm, rng)
            t2 = time.perf_counter_ns()
            a_o.update(arm, r, t, ctx)
            t3 = time.perf_counter_ns()
            peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
            msg = {"round": t, "item": int(arm), "policy": alg}
            if card_kb:
                msg["card"] = card
            lat.append(((t1 - t0) + (t3 - t2)) / 1e6)
            bw.append(len(json.dumps(msg).encode()) / 1024.0)
            mem.append(peak)
        state.append(len(pickle.dumps(a_o)))
    return np.array(lat), np.array(bw), np.array(mem), int(np.mean(state))


def main():
    rows, regional = [], {}
    for cell in CELLS:
        for alg in E.algs_for(cell):
            l, b, m, st = profile(cell, alg)
            rec = {"cell": cell, "algorithm": alg, "median_ms": float(np.median(l)), "p95_ms": float(np.percentile(l, 95)),
                   "payload_kb_mean": float(b.mean()), "payload_kb_max": float(b.max()),
                   "peak_alloc_kb_median": float(np.median(m) / 1024), "peak_alloc_kb_max": float(m.max() / 1024),
                   "state_kb": st / 1024}
            ccm_r = {}
            for reg, v in guf.REGIMES.items():
                rec[f"L_{reg}"] = guf.latency_violation(l, v["delta_ms"])
                rec[f"Vbw_{reg}"] = guf.bandwidth_violation(b, v["B_kb"])
                rec[f"CCM_{reg}"] = ccm_r[reg] = guf.ccm(l, b, v["delta_ms"], v["B_kb"])
            d = guf.regional_dispersion(ccm_r)
            rec["CCM_regional_range"] = d["range"]; rec["CCM_worst_regime"] = d["worst_regime"]
            rows.append(rec); print(cell, alg, f"{rec['median_ms']:.4f} ms, {rec['payload_kb_mean']:.3f} KB", flush=True)
    df = pd.DataFrame(rows); df.to_csv(E.OUT / "resource_profile.csv", index=False)
    # injected bandwidth violation: 60 KB card on one representative algorithm per family
    inj = {}
    for alg in ("B3_TS", "B2_UCB1", "B5_Greedy"):
        l, b, m, st = profile("S1_K10_T10000", alg, card_kb=CARD_KB)
        inj[alg] = {reg: {"Vbw": guf.bandwidth_violation(b, v["B_kb"]), "CCM": guf.ccm(l, b, v["delta_ms"], v["B_kb"]),
                          "flagged": guf.ccm(l, b, v["delta_ms"], v["B_kb"]) > 0} for reg, v in guf.REGIMES.items()}
        inj[alg]["regional"] = guf.regional_dispersion({reg: inj[alg][reg]["CCM"] for reg in guf.REGIMES})
    out = {"provenance": E.provenance() | {"processor": platform.processor(), "machine": platform.machine()},
           "runs": N_RUNS, "rounds": MAX_T, "card_kb": CARD_KB, "injected_card": inj,
           "max_payload_kb_no_card": float(df.payload_kb_max.max()),
           "all_CCM_zero_without_card": bool((df[[c for c in df if c.startswith("CCM_") and c != "CCM_worst_regime" and c != "CCM_regional_range"]] == 0).all().all()),
           "NCR_regional_range": 0.0, "note_NCR": "regret does not depend on the connectivity regime in S1 to S5"}
    E.write_json(out, E.OUT / "resource_profile.json")
    print(json.dumps(inj, indent=1, default=str)[:2000])


if __name__ == "__main__":
    main()
