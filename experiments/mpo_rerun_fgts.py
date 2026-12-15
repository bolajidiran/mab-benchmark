"""mpo_rerun_fgts.py (release 1.4.0): re-run the MPO-wrapped FG-TS after the switching
threshold was decoupled from the FG-TS parameter lambda (h_t = sqrt(2 ln t / W), W = 100,
for every algorithm). The MPO runs of the other four algorithms already used lambda = 0
and are unchanged. Replaces the FG-TS MPO rows of layers26_mpo_runs.csv and
layers26_mpo_changepoints.csv and the FG-TS rows of layers26_mpo_summary.csv; keeps a
copy of the 1.3.0 files with suffix _v130.
"""
import shutil
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import stats

import exp_common as E
from run_layers_2_6 import run_one, CELL_ENV

if __name__ == "__main__":
    for f in ("layers26_mpo_runs.csv", "layers26_mpo_changepoints.csv", "layers26_mpo_summary.csv"):
        old = E.OUT / f; bak = E.OUT / f.replace(".csv", "_v130.csv")
        if not bak.exists():
            shutil.copy(old, bak)
    runs = pd.read_csv(E.OUT / "layers26_mpo_runs_v130.csv")
    cps_old = pd.read_csv(E.OUT / "layers26_mpo_changepoints_v130.csv")
    summ = pd.read_csv(E.OUT / "layers26_mpo_summary_v130.csv")
    jobs = [(c, "FG-TS", i, True) for c in CELL_ENV for i in range(E.N_RUNS)]
    with ProcessPoolExecutor(2) as ex:
        out = list(ex.map(run_one, jobs))
    new = pd.DataFrame([{k: v for k, v in o.items() if k not in ("flags", "resets", "cp_info")} |
                        {"n_flags": len(o["flags"]), "n_resets": len(o["resets"])} for o in out])
    keep = ~((runs.algorithm == "FG-TS") & (runs.mpo))
    runs = pd.concat([runs[keep], new], ignore_index=True)
    runs.to_csv(E.OUT / "layers26_mpo_runs.csv", index=False)
    cps = [{"algorithm": o["algorithm"], "run": o["run"], **r} for o in out if "cp_info" in o for r in o["cp_info"]["change_points"]]
    cps = pd.concat([cps_old[cps_old.algorithm != "FG-TS"], pd.DataFrame(cps)], ignore_index=True)
    cps.to_csv(E.OUT / "layers26_mpo_changepoints.csv", index=False)
    false = {o["run"]: len(o["cp_info"]["false_alarms"]) for o in out if "cp_info" in o}
    for c in CELL_ENV:
        p = runs[(runs.cell == c) & (runs.algorithm == "FG-TS") & (~runs.mpo)].sort_values("run").regret.to_numpy()
        m = runs[(runs.cell == c) & (runs.algorithm == "FG-TS") & (runs.mpo)].sort_values("run")
        q = m.regret.to_numpy()
        idx = summ[(summ.cell == c) & (summ.algorithm == "FG-TS")].index[0]
        summ.loc[idx, ["regret_mpo", "change_pct", "wilcoxon_p", "flags_per_run", "resets_per_run"]] = [
            q.mean(), 100 * (q.mean() - p.mean()) / p.mean(), float(stats.wilcoxon(q, p).pvalue) if not np.allclose(p, q) else None,
            m.n_flags.mean(), m.n_resets.mean()]
        if c.startswith("S3"):
            s = cps[cps.algorithm == "FG-TS"]; dropped = s[s.mean_change_of_acting_arm < -0.1]
            summ.loc[idx, "detected_all_cp"] = s.detected.mean()
            summ.loc[idx, "detected_when_acting_arm_dropped_by_0.1+"] = dropped.detected.mean() if len(dropped) else None
            summ.loc[idx, "median_delay"] = float(s.delay.dropna().median())
            summ.loc[idx, "false_alarms_per_run"] = float(np.mean(list(false.values())))
    summ.to_csv(E.OUT / "layers26_mpo_summary.csv", index=False)
    print(summ[summ.algorithm == "FG-TS"].round(3).to_string())
    print(pd.read_csv(E.OUT / "layers26_mpo_summary_v130.csv").query("algorithm == 'FG-TS'").round(3).to_string())
