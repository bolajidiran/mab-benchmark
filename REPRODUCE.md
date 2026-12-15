# Reproducing every experiment of the thesis

*Developing a Unified Performance Model of Multi-Armed Bandit Recommender Systems*
(Ojediran Alaba Bolaji, Lagos State University, 2026), package `mab_benchmark` 1.4.0.

One command runs the whole experimentation of the thesis, from the systematic-review statistics
to the certificates, tables and figures, on one machine and without the internet:

```
python run_all.py
```

The rest of this file explains what that command needs, what it runs, how long it takes and how
to check that a new run reproduces the committed results.

## 1. One-time set-up

**Python.** 64-bit Python 3.13 or 3.14, on Windows or Linux. Every package of
`requirements-reproduce.txt` has a ready-built wheel for both versions on both systems.

**Packages.** With the internet:

```
python -m pip install -r requirements-reproduce.txt
```

Without the internet: on any machine that is online, run `scripts\make_wheelhouse.bat` (Windows)
or `scripts/make_wheelhouse.sh` (Linux) once; it downloads every package into `wheelhouse/`
(about 250 MB). Copy the repository with that folder to the offline machine and run
`scripts\install_offline.bat` or `scripts/install_offline.sh`.

**Check.** `python run_all.py --check` lists missing packages, which datasets are present and
whether every committed data file is intact (SHA-256 against `data/MANIFEST.json`).

## 2. Data

| Data | In git | Used by | Licence |
|---|---|---|---|
| Open Bandit Dataset, cleaned logs (`data/obd_clean/`) | yes | S4, S6, H4, Layers 2 and 6 | CC BY 4.0 |
| Open Bandit Dataset, 10,000-row sample (`third_party/ope-ts-recsys-2025/obd/`) | yes | H4 and S6 sample runs, Jeunen (2025) re-run | CC BY 4.0 |
| KuaiRec small matrix, compact (`kuairec_dataset/small_matrix_compact.npz`) | yes | H3, S4 bridge, BCS lower bounds | CC BY-SA 4.0 |
| Systematic-review workbooks (`slr/data/`) | yes | review counts, PRISMA, H1, GUF weights | MIT |
| Open Bandit Dataset, raw logs (`open_bandit_dataset/`, 11 GB) | no (too large) | rebuild of the cleaned logs, keep-duplicates sensitivity, Saito et al. validity check | CC BY 4.0 |
| Pires et al. (2025) code with MovieLens 100K (`third_party/exploit-over-explore/`) | no (no redistribution licence) | Pires et al. re-run | none stated; GroupLens terms |
| Izri et al. (2026) code and data (`third_party/Stochastic-linear-bandits/`) | no (no licence) | Izri et al. re-run | none stated |

Everything marked "yes" is enough for every stage except the three that the last three rows
unlock. Those stages are skipped, with a message, when their inputs are absent:

* raw OBD: download the full Open Bandit Dataset from <https://research.zozo.com/data.html> and
  unpack it so that `open_bandit_dataset/random/all/all.csv` and `open_bandit_dataset/bts/all/all.csv`
  exist (and `men/`, `women/` for the validity check). With the raw logs present, `obd_prepare`
  rebuilds `data/obd_clean/` from scratch and checks that the arrays are identical to the
  committed ones.
* re-run code: `python third_party/fetch.py` clones each repository at the commit pinned in
  `third_party/manifest.json` and applies the patch in `third_party/patches/` (seed from the
  environment, CPU execution). This is the only step that needs the internet; after it the
  re-runs are offline.

## 3. The stages

`python run_all.py --list` prints this table with each stage's inputs.

| Stage | What it reproduces | Time (2 cores) |
|---|---|---|
| `slr_counts`, `slr_prisma`, `slr_s7` | the 95 counts of the 234-study extraction (145 of 234 report regret), PRISMA diagrams, Supplementary File S7 | minutes |
| `suite` | the synthetic suite: 21 cells of S1 to S5, every algorithm, 30 seeds | about 1 h |
| `curves` | learning curves and the FG-TS lambda sweep | about 20 min |
| `greedy`, `reversals`, `ncr_bound` | greedy baseline B5 against the best explorer; verdict reversals; NCR against the Lai-Robbins bound | minutes |
| `h1` | H1, the pre-registered comparability test, and its 234-study re-parameterisation | about 4 h |
| `latency` | per-round latency, CCM and the same-machine control (H2), measured on this machine | about 30 min |
| `layers26` | Layers 2 and 6: Meta-Policy Orchestrator, CCM stress tests, explainer | about 15 min |
| `bcs_error` | false-pass and false-fail rates of the BCS gate | about 7 h |
| `obd_prepare` | OBD Fixes 1 to 5 and the S4 replay | about 2.5 h |
| `obd_sensitivity`, `saito` | keep-duplicates variant; validity check against Saito et al. (2021) (raw logs only) | about 2.5 h and 2 h |
| `kuairec` | H3: online truth against replays on KuaiRec; BCS lower bounds | about 75 min |
| `s4_bridge` | the S4 bridge (Tier 1 and Tier 2), replay diagnostics, BCS and BCS_R, B5 on S4 | about 2.5 h |
| `h4` | H4: NED and ERS on the OBD sample and the full log | about 1.5 h |
| `s6` | S6: slate setting with position-aware replay, sample and full log | about 4 h |
| `reruns` | re-runs of Pires et al. (2025), Jeunen (2025) and Izri et al. (2026) at 30 seeds, the not-runnable checks and the verdicts | about 15 h |
| `tables`, `leaderboard`, `figures`, `tests` | Chapter Four and Five tables, GUF sweep and anchor check, certificates (C1/C3/C4), figures, 173 tests | about 30 min |

The times are estimates for a 2-core machine with `--jobs 2`; `--jobs` set to the number of
cores shortens the parallel stages. The whole run takes about two days on 2 cores.

## 4. Running

```
python run_all.py                     every stage whose inputs are present, in order
python run_all.py --only s4 h4        a group or single stages (ids from --list)
python run_all.py --from s4_bridge    start at a stage
python run_all.py --jobs 8            more worker processes
python run_all.py --quick             a smoke test of the chain (short settings)
```

The run is resumable. A finished stage is marked in `reproduce_logs/<mode>/<stage>.done` and
skipped next time (`--force` repeats it); the long stages also resume inside the stage. Each
stage's full output goes to `reproduce_logs/<mode>/<stage>.log`, and the pipeline stops at the
first failure, so fixing it and running the same command again continues from there.

By default results are written where the thesis results live (`experiments/results/`,
`obd_preprocessing/outputs/`, `experiments/reruns/results/`), so `git diff` shows any change.

## 5. Checking that a run reproduces the thesis

```
python run_all.py --fresh
```

writes every result to `reproduction/` instead (the committed results stay untouched) and ends
with `compare_results.py`, which writes `reproduction/COMPARISON.md`: for every file the run
rewrote, whether each number equals the committed one (relative tolerance 1e-6). Timing and memory
fields are listed but not judged, because they depend on the machine. The synthetic suite, the
replays and the re-runs use the fixed seed table of the package (`SEED_TABLE[0:30]`), so with the
package versions of `requirements-reproduce.txt` the numbers are expected to match; a different
NumPy, SciPy or scikit-learn version can change the last digits.

Three files are regenerated in place even in `--fresh` mode: `Leaderboard/`,
`fgts_submission.json` and `FRAMEWORK_STATUS.*` (the repository's own records); `git diff` shows
whether they changed.

`--quick` writes to `reproduction/quick/`: it starts from a copy of the committed results, runs
every stage with short settings (two synthetic cells, a few replications, the smoke options of the
long stages, the cleaned OBD caches instead of the full replay) and compares. Its numbers are not
the thesis numbers; it only shows, in about an hour, that every stage runs on the machine.

## 6. What is not re-run

* `experiments/results/h1_studies_buggy_recording.csv` is the archived record of an H1 run with a
  recording error, kept for transparency; no script produces it.
* The re-run of S. Yang et al. (2024) and of Sanz-Cruzado et al. (2019) is not possible from their
  public repositories (missing files; a Java build with external downloads). The `reruns` stage
  records this in `experiments/reruns/results/` instead of running them.
* The literature searches of the systematic review were run once, on the
  databases named in Chapter Two; their exported records are the frozen inputs in `slr/`.
