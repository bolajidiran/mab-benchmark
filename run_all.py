#!/usr/bin/env python
"""
run_all.py: every experiment of the thesis, from the raw data to the tables and figures,
in one ordered, resumable pipeline.

  Thesis : Developing a Unified Performance Model of Multi-Armed Bandit Recommender Systems
           (Ojediran Alaba Bolaji, Lagos State University, 2026)
  Package: mab_benchmark 1.4.0

Usage (from the repository root, on Windows or Linux):

    python run_all.py --list                 show the stages, what they need and how long they take
    python run_all.py                        run every stage whose inputs are present, in order
    python run_all.py --fresh                the same, but write every result to reproduction/
                                             (the committed results stay untouched) and finish
                                             by comparing the two (reproduction/COMPARISON.md)
    python run_all.py --only s4 h4           run some stages (ids or groups)
    python run_all.py --from s4_bridge       start at a stage
    python run_all.py --quick                smoke test of the whole chain (about an hour): every
                                             stage runs with short settings on top of the committed
                                             results, in reproduction/quick/; NOT the thesis numbers
    python run_all.py --jobs 4               worker processes for the parallel stages

A stage that finished is marked in reproduce_logs/<stage>.done and is skipped next time
(--force re-runs it). Each stage writes its full output to reproduce_logs/<stage>.log.
Nothing needs the internet once the data and the third-party copies are in place
(python run_all.py --check reports what is present; see REPRODUCE.md).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
EXP = REPO / "experiments"
OBD = REPO / "obd_preprocessing"
SLR = REPO / "slr"
LOGS = REPO / "reproduce_logs"
PY = sys.executable


# --------------------------------------------------------------------------- inputs
def raw_obd():
    raw = Path(os.environ.get("MAB_OBD_RAW", REPO / "open_bandit_dataset"))
    return all((raw / p / "all" / "all.csv").exists() for p in ("random", "bts"))


def raw_obd_campaigns():
    raw = Path(os.environ.get("MAB_OBD_RAW", REPO / "open_bandit_dataset"))
    return all((raw / p / c / f"{c}.csv").exists() for p in ("random", "bts") for c in ("all", "men", "women"))


def kuairec():
    d = REPO / "kuairec_dataset"
    return (d / "small_matrix_compact.npz").exists() or any(d.glob("**/small_matrix.csv")) or any(d.glob("*.zip"))


def tp(name):
    return (REPO / "third_party" / name).exists()


NEEDS = {
    "obd_clean": (lambda: raw_obd() or (REPO / "data" / "obd_clean" / "clean_bts.npz").exists(),
                  "data/obd_clean/ (committed) or the raw OBD in open_bandit_dataset/"),
    "obd_raw": (raw_obd, "the raw Open Bandit Dataset in open_bandit_dataset/ (random/all, bts/all)"),
    "obd_raw_campaigns": (raw_obd_campaigns, "the raw OBD with the all, men and women campaigns"),
    "kuairec": (kuairec, "kuairec_dataset/small_matrix_compact.npz (committed) or KuaiRec.zip"),
    "obp": (lambda: tp("ope-ts-recsys-2025"), "third_party/ope-ts-recsys-2025 (committed)"),
    "pires": (lambda: tp("exploit-over-explore"), "third_party/exploit-over-explore (python third_party/fetch.py)"),
    "izri": (lambda: tp("Stochastic-linear-bandits"), "third_party/Stochastic-linear-bandits (python third_party/fetch.py)"),
}


# --------------------------------------------------------------------------- stages
def py(script, *args, cwd=REPO):
    return {"cmd": [PY, "-W", "ignore", str(script), *map(str, args)], "cwd": cwd}


def stages(jobs, quick, fresh_dir):
    J = str(jobs)
    obd_out = (fresh_dir / "obd_outputs") if fresh_dir else OBD / "outputs"
    S = []

    def add(sid, group, desc, steps, needs=(), minutes=0, quick_steps=None, skip_quick=False):
        S.append({"id": sid, "group": group, "desc": desc, "steps": steps, "needs": list(needs), "minutes": minutes,
                  "quick_steps": quick_steps, "skip_quick": skip_quick})

    # ---- 0. the systematic review (Chapter Two; Supplementary Files S1 to S3 and S7) ----
    add("slr_counts", "slr", "Recompute the 95 counts of the 234-study extraction workbook (145 of 234 regret, ...)",
        [py(SLR / "slr_statistics.py")], minutes=1)
    add("slr_prisma", "slr", "PRISMA flow diagrams (234-study review; framework search, other methods)",
        [py(SLR / "prisma_main_234.py"), py(SLR / "prisma_other_methods.py")], minutes=1)
    add("slr_s7", "slr", "Supplementary File S7: framework feature matrix (frozen search records)",
        [py(SLR / "framework_search" / "build_s7.py", cwd=SLR / "framework_search")], minutes=1)

    # ---- 1. synthetic settings S1 to S5 (Chapter Four) ----
    add("suite", "synthetic", "Synthetic suite: 21 cells x all algorithms x 30 seeds (raw arrays)",
        [py(EXP / "run_synthetic_suite.py", "--jobs", J)], minutes=60,
        quick_steps=[py(EXP / "run_synthetic_suite.py", "--jobs", J, "--only", *QUICK_CELLS)])
    add("curves", "synthetic", "Learning curves (S1, S3, S4 synthetic) and the FG-TS lambda sweep",
        [py(EXP / "run_curves_lambda.py", "--jobs", J)], minutes=20, skip_quick=True)
    add("greedy", "synthetic", "Greedy baseline B5 against the best explorer in each of the 21 cells",
        [py(EXP / "greedy_vs_explorers.py")], minutes=1)
    add("reversals", "synthetic", "Verdict reversals under protocol choices (horizon, seeds, test)",
        [py(EXP / "verdict_reversals.py")], minutes=5)
    add("ncr_bound", "synthetic", "Empirical NCR against the Lai-Robbins bound on S1",
        [py(EXP / "ncr_bound_figure.py")], minutes=2)
    add("h1", "synthetic", "H1: pre-registered comparability test (and its 234-study re-parameterisation)",
        [py(EXP / "h1_comparability.py", "--jobs", J), py(EXP / "h1_comparability_234.py", "--jobs", J),
         py(EXP / "h1_post_234.py")], minutes=240,
        quick_steps=[py(EXP / "h1_comparability_234.py", "--jobs", J, "--R", 2, "--n-perm", 200)])
    add("latency", "synthetic", "Per-round latency and CCM on THIS machine; same-machine control; payload and memory (H2)",
        [py(EXP / "run_latency.py"), py(EXP / "latency_control.py"), py(EXP / "run_resource_profile.py")], minutes=30,
        skip_quick=True)
    add("bcs_error", "synthetic", "False-pass and false-fail rates of the BCS gate on fully observed instances",
        [py(EXP / "bcs_error_rates.py", "--jobs", J)], minutes=420,
        quick_steps=[py(EXP / "bcs_error_rates.py", "--jobs", J, "--smoke")])

    # ---- 2. the Open Bandit Dataset (S4; Chapter Four, Real-Data Evaluation) ----
    add("obd_prepare", "s4", "OBD Fixes 1 to 5 (from the raw logs if present, else the committed cleaned caches) and the S4 replay",
        [py(OBD / "prepare.py"), py(OBD / "step2_fix3_positions.py"), py(OBD / "step3_fix4_context.py"),
         py(OBD / "step4_fix1_fix2_slices.py"), py(OBD / "step5_run_s4_replay.py", "--jobs", J),
         py(REPO / "s4_obd_experiment.py"), py(REPO / "s4_bernoulli_ts_experiment.py")],
        needs=["obd_clean"], minutes=150, quick_steps=[py(OBD / "prepare.py")])
    add("layers26", "s4", "Layers 2 and 6: Meta-Policy Orchestrator on S3/S1, CCM stress tests, explainer on S1 and OBD",
        [py(EXP / "run_layers_2_6.py", "--jobs", J)], needs=["obd_clean"], minutes=15)
    add("obd_sensitivity", "s4", "Sensitivity: keep the duplicate rows (needs the raw logs)",
        [py(OBD / "prepare.py", "--variant", "keep_duplicates"),
         py(OBD / "step2_fix3_positions.py", "--variant", "keep_duplicates"),
         py(OBD / "step3_fix4_context.py", "--variant", "keep_duplicates"),
         py(OBD / "step4_fix1_fix2_slices.py", "--variant", "keep_duplicates"),
         py(OBD / "step5_run_s4_replay.py", "--jobs", J, "--variant", "keep_duplicates"),
         py(REPO / "s4_obd_experiment.py", "--variant", "keep_duplicates"),
         py(REPO / "s4_bernoulli_ts_experiment.py", "--variant", "keep_duplicates", "--skip-track0"),
         py(OBD / "compare_variants.py")], needs=["obd_raw"], minutes=150, skip_quick=True)
    add("saito", "s4", "Validity check against Saito et al. (2021), four tests (needs the raw logs, all campaigns)",
        [py(REPO / "validation" / "saito2020" / f) for f in ("s0_prepare_logs.py", "test1_on_policy_ctr.py",
         "test2_external_validity.py")] + [py(REPO / "validation" / "saito2020" / "test3_test4_ope_benchmark.py", "--all")]
        + [py(REPO / "validation" / "saito2020" / f) for f in ("summarise_validation.py", "make_figures.py")],
        needs=["obd_raw_campaigns"], minutes=120, skip_quick=True)
    add("kuairec", "s4", "KuaiRec: online truth against replays (H3), gate lower bounds",
        ([py(EXP / "kuairec_compact.py")] if not (REPO / "kuairec_dataset" / "small_matrix_compact.npz").exists() else [])
        + [py(EXP / "kuairec_bias.py", "--jobs", J), py(EXP / "kuairec_bcs_lower_bound.py")],
        needs=["kuairec"], minutes=75,
        quick_steps=[py(EXP / "kuairec_bias.py", "--jobs", J, "--n-runs", 2), py(EXP / "kuairec_bcs_lower_bound.py")])
    add("s4_bridge", "s4", "S4 bridge: full-log Tier 2, domain-matched Tier 1, replay diagnostics, BCS_R, lower bounds, B5 on S4",
        [py(EXP / "s4_bcs_bridge.py", "--jobs", J),
         py(EXP / "s4_replay_bias.py", "--jobs", J), py(EXP / "s4_bcs_replay.py"), py(EXP / "s4_bcs_lower_bound.py"),
         py(EXP / "s4_add_b5.py"), py(EXP / "s4_b5_pooled.py")],
        needs=["obd_clean", "kuairec"], minutes=150, skip_quick=True)
    add("h4", "s4", "H4: NED and ERS on the OBD sample and on the full log",
        [py(EXP / "h4_ned_ers.py", "--reps", 20), py(EXP / "h4_ned_ers.py", "--obd", OBD / "cache", "--reps", 20)],
        needs=["obd_clean", "obp"], minutes=90,
        quick_steps=[py(EXP / "h4_ned_ers.py", "--reps", 2)])
    add("s6", "s4", "S6: slate setting with position-aware replay (sample and full log)",
        [py(EXP / "s6_slate_replay.py", "--runs", 30), py(EXP / "s6_slate_replay.py", "--obd", OBD / "cache", "--runs", 30,
                                                         "--blind-runs", 10)],
        needs=["obd_clean", "obp"], minutes=240, quick_steps=[py(EXP / "s6_slate_replay.py", "--runs", 3)])

    # ---- 3. re-runs of published comparisons (Chapter Four) ----
    add("reruns", "reruns", "Pires et al. (2025), Jeunen (2025), Izri et al. (2026) at 30 seeds; not-runnable checks; verdicts",
        [py(EXP / "reruns" / "run_reruns.py")], needs=["obp", "pires", "izri"], minutes=900,
        quick_steps=[py(EXP / "reruns" / "run_reruns.py", "--only", "jeunen", "check", "analyse", "--seeds", 2)])

    # ---- 4. tables, certificates, figures, tests ----
    add("tables", "assemble", "Chapter Four and Five tables, GUF Pareto and weight sweep, GUF anchor check",
        [py(EXP / "build_tables.py"), py(EXP / "guf_anchor_check.py")], minutes=5)
    add("leaderboard", "assemble", "Certificates (C1/C3/C4) and the repository leaderboard",
        [py(EXP / "build_leaderboard.py")], minutes=5)
    res = (fresh_dir / "results") if fresh_dir else EXP / "results"
    add("tests", "assemble", "The test suite of mab_benchmark (173 tests); record read by the framework scorecard",
        # --basetemp: pytest's temporary folders inside the repository (reproduce_logs/, git-ignored), not in
        # the system temp folder, which can be unreadable (WinError 5 on C:/Users/<user>/AppData/Local/Temp/pytest-of-<user>)
        [{"cmd": [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={LOGS / 'pytest_tmp'}",
                  f"--junitxml={res / 'pytest_v120.xml'}", "tests"],
          "cwd": REPO}], minutes=12)
    add("figures", "assemble", "Figures of Chapters Four and Five and the framework scorecard",
        [py(EXP / "make_figures.py"), py(EXP / "thesis_figures.py"), py(EXP / "framework_status.py")], minutes=5)
    return S


# --------------------------------------------------------------------------- running
# Where each result family lives, and the environment variable that redirects it. In --fresh and
# --quick mode every family is first copied from the committed results into reproduction/, so a
# stage that cannot run on this machine (missing data) leaves the committed inputs for the next
# stage; compare_results.py then compares only the files that this run rewrote.
SEED_DIRS = {"MAB_RESULTS_DIR": "results", "MAB_OBD_OUTPUTS": "obd_outputs", "MAB_RERUN_RESULTS": "reruns",
             "MAB_SAITO_OUT": "saito_outputs", "MAB_ROOT_OUT": "root"}
SEED_FROM = {"results": EXP / "results", "obd_outputs": OBD / "outputs", "reruns": EXP / "reruns" / "results",
             "saito_outputs": REPO / "validation" / "saito2020" / "outputs"}
# resume caches: never seeded, so a fresh run recomputes them instead of skipping the work
NO_SEED = {"results": ["raw", "bcs_err_cache", "_cache", "h1_studies.csv", "h1_studies_234.csv", "h1_truth.csv",
                       "s6_slate_*_partial.json"],
           "reruns": ["pires_runs", "jeunen_runs", "izri_runs"]}
ROOT_FILES = ["s4_obd_results.json", "s4_obd_summary.txt", "s4_obd_learning.png", "s4_bernoulli_ts_results.json",
              "s4_bernoulli_ts_summary.txt", "s4_bernoulli_ts_learning.png"]


QUICK_CELLS = ["S1_K10_T500", "S5_K500_T50"]        # the two cells the --quick suite recomputes


def seed(fresh_dir, quick=False):
    """Copy the committed results into fresh_dir once, keeping their timestamps."""
    if (fresh_dir / "START").exists():
        return
    for sub, src in SEED_FROM.items():
        if src.exists():
            shutil.copytree(src, fresh_dir / sub, dirs_exist_ok=True, copy_function=shutil.copy2,
                            ignore=shutil.ignore_patterns(*(([f"{c}__*.npy" for c in QUICK_CELLS] if sub == "results" else [])
                                                            if quick else NO_SEED.get(sub, [])), "__pycache__"))
        else:
            (fresh_dir / sub).mkdir(parents=True, exist_ok=True)
    (fresh_dir / "root").mkdir(parents=True, exist_ok=True)
    for f in ROOT_FILES:
        if (REPO / f).exists():
            shutil.copy2(REPO / f, fresh_dir / "root" / f)
    (fresh_dir / "START").write_text(str(time.time()))


def environment(fresh_dir, quick):
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1"); env.setdefault("MKL_NUM_THREADS", "1"); env.setdefault("OPENBLAS_NUM_THREADS", "1")
    # the vendored Open Bandit Pipeline 0.5.5 comes first, so a different obp installed with pip
    # (for example 0.4.x, whose estimator arguments differ) cannot shadow it
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), str(EXP), str(REPO / "third_party" / "ope-ts-recsys-2025"),
                                         env.get("PYTHONPATH", "")])
    env["MPLBACKEND"] = "Agg"
    # stage output goes to log files; on Windows Python would encode it as cp1252, which has no
    # Greek letters (lambda, rho) and stops a script at its first print of one
    env["PYTHONIOENCODING"] = "utf-8"
    if fresh_dir:
        for key, sub in SEED_DIRS.items():
            env[key] = str(fresh_dir / sub)
    if quick:
        env["H4_NROLL"] = "5"
    return env


def run_stage(st, env, quick, logdir, force):
    done = logdir / f"{st['id']}.done"
    if done.exists() and not force:
        return "skipped (done)", 0.0
    if quick and st["skip_quick"]:
        return "skipped in --quick", 0.0
    for n in st["needs"]:
        ok, what = NEEDS[n]
        if not ok():
            return f"skipped: needs {what}", 0.0
    steps = st["quick_steps"] if (quick and st["quick_steps"]) else st["steps"]
    t0 = time.time()
    stepdir = logdir / "steps"; stepdir.mkdir(exist_ok=True)
    with open(logdir / f"{st['id']}.log", "a", encoding="utf-8") as log:
        for i, s in enumerate(steps):
            # every finished step is marked too, so a stage that failed half-way resumes at the failed step
            tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", " ".join(Path(c).name for c in s["cmd"][3:]))[:120]
            mark = stepdir / f"{st['id']}.{i:02d}.{tag}.done"
            if force and mark.exists():
                mark.unlink()
            if mark.exists():
                log.write(f"\n$ {' '.join(s['cmd'])}\n(finished earlier, skipped)\n"); log.flush()
                continue
            log.write(f"\n$ {' '.join(s['cmd'])}\n"); log.flush()
            r = subprocess.run(s["cmd"], cwd=s["cwd"], env=env, stdout=log, stderr=subprocess.STDOUT)
            if r.returncode:
                what = "pytest" if s["cmd"][1:3] == ["-m", "pytest"] else Path(s["cmd"][3]).name
                return f"FAILED (exit {r.returncode}) at {what}; see {log.name}", time.time() - t0
            mark.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    done.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    return "ok", time.time() - t0


def check(all_stages):
    print(f"Python {platform.python_version()} on {platform.platform()}")
    missing = []
    for mod in ("numpy", "scipy", "pandas", "sklearn", "matplotlib", "yaml", "openpyxl", "docx", "pytest", "torch"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    print("python packages missing:", ", ".join(missing) or "none",
          "(install: pip install -r requirements-reproduce.txt)" if missing else "")
    for n, (ok, what) in NEEDS.items():
        print(f"  [{'x' if ok() else ' '}] {n:18s} {what}")
    man = REPO / "data" / "MANIFEST.json"
    if man.exists():
        r = subprocess.run([PY, str(REPO / "data" / "verify_data.py")], capture_output=True, text=True)
        print(r.stdout.strip())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true"); ap.add_argument("--check", action="store_true")
    ap.add_argument("--only", nargs="*"); ap.add_argument("--from", dest="start")
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fresh", action="store_true"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    fresh_dir = (REPO / "reproduction" / "quick") if a.quick else ((REPO / "reproduction") if a.fresh else None)
    S = stages(a.jobs, a.quick, fresh_dir)
    if a.list:
        tot = 0
        for st in S:
            needs = ", ".join(st["needs"]) or "-"
            print(f"{st['id']:16s} {st['group']:9s} ~{st['minutes']:4d} min  needs: {needs:28s} {st['desc']}")
            tot += st["minutes"]
        print(f"\ntotal about {tot / 60:.0f} hours on 2 cores (--jobs 2); more cores shorten the parallel stages")
        return
    if a.check:
        check(S); return
    sel = S
    if a.only:
        sel = [s for s in S if s["id"] in a.only or s["group"] in a.only]
    if a.start:
        ids = [s["id"] for s in S]
        sel = [s for s in sel if ids.index(s["id"]) >= ids.index(a.start)]
    sel = [s for s in sel if s["id"] not in a.skip and s["group"] not in a.skip]
    logdir = LOGS / ("quick" if a.quick else ("fresh" if a.fresh else "main"))
    logdir.mkdir(parents=True, exist_ok=True)
    if fresh_dir:
        fresh_dir.mkdir(parents=True, exist_ok=True)
        seed(fresh_dir, a.quick)
    env = environment(fresh_dir, a.quick)
    summary = []
    print(f"mab_benchmark reproduction: {len(sel)} stages; logs in {logdir}")
    for st in sel:
        print(f"[{time.strftime('%H:%M:%S')}] {st['id']:16s} {st['desc']}", flush=True)
        status, sec = run_stage(st, env, a.quick, logdir, a.force)
        print(f"{'':12s}-> {status} ({sec / 60:.1f} min)", flush=True)
        summary.append({"stage": st["id"], "status": status, "minutes": round(sec / 60, 1)})
        if status.startswith("FAILED"):
            print("stopping; fix the failure and run again (finished stages are skipped)")
            break
    (logdir / "summary.json").write_text(json.dumps(summary, indent=1))
    if fresh_dir and not any(s["status"].startswith("FAILED") for s in summary):
        subprocess.run([PY, str(REPO / "compare_results.py"), str(fresh_dir)] + (["--quick"] if a.quick else []), env=env)


if __name__ == "__main__":
    main()
