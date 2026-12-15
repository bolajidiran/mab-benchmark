"""latency_control.py (release 1.4.0): same-machine latency control. B5 Greedy and B5L were
timed on a different machine from the other algorithms (machine column of latency_profile.csv);
this times B3 Thompson sampling, B5 Greedy and B2 UCB1 on the current machine with the protocol
of run_latency.py (5 runs x 2,000 rounds), so that B5's stress-budget L can be compared with B3's
on one machine. Output: results/latency_same_machine_control.json
"""
import json
import platform

import numpy as np

import exp_common as E
import run_latency as R

PAIRS = [("S1_K10_T10000", "B3_TS"), ("S1_K10_T10000", "B5_Greedy"), ("S4_SYNTHETIC_K50_T10000", "B2_UCB1")]

if __name__ == "__main__":
    out = {}
    for c, a in PAIRS:
        l = R.profile(c, a)
        out[f"{c}|{a}"] = {"median": float(np.median(l)), "L": float(np.maximum(0, l / 0.5 - 1).mean()), "max": float(l.max())}
    out["machine"] = platform.platform()
    E.write_json(out, E.OUT / "latency_same_machine_control.json")
    print(json.dumps(out, indent=1))
