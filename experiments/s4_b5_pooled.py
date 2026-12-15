"""s4_b5_pooled.py (release 1.4.0): B5 Greedy on the pooled OBD stream (both logs, rejection
sampling with the uniform floor), the stream of the S4 GUF rows (Table 4.9), with the block
replay of s4_bcs_bridge (validated against step 5). 30 runs, same seeds and coins.
Output: results/s4_b5_pooled.json"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import exp_common as E
import s4_bcs_bridge as B

if __name__ == "__main__":
    with ProcessPoolExecutor(2, initializer=B._init, initargs=("pooled",)) as ex:
        runs = list(ex.map(B.job_full, [("B5_Greedy", i) for i in range(E.N_RUNS)]))
    ctr = np.array([r["ctr"] for r in runs])
    out = {"algorithm": "B5_Greedy", "stream": "pooled", "runs": len(runs), "mean_ctr": float(ctr.mean()),
           "sd_ctr": float(ctr.std(ddof=1)), "mean_accepted": float(np.mean([r["accepted"] for r in runs])),
           "per_run": runs, "provenance": E.provenance()}
    E.write_json(out, E.OUT / "s4_b5_pooled.json"); print(out["mean_ctr"], out["mean_accepted"])
