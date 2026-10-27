# Changelog

## 1.4.0

One release for everything added after 1.3.0 (an interim 1.3.1 label is withdrawn). Every
1.2.0 and 1.3.0 result of the environments, the earlier baselines, the seeds and the stream
layout reproduces exactly; the changes below are additions, except where marked.

Baselines
- New mandatory baseline B5 Greedy (`mab_benchmark.baselines.Greedy`, registry name
  `B5_Greedy`): one pull of every arm, then pure exploitation; in S4 the greedy linear model
  `Lin` runs as `B5L_GreedyLinear`. Added to the mandatory sets of the runner, the Certifier
  and the study files (Pires et al., 2025; Vermorel and Mohri, 2005).

New modules (Supplementary File S5, Table S5.2, U1 and U3)
- `analysis.ned`: Normalised Ecosystem Deficit, NED = beta D + (1 - beta) G against the
  closed-form uniform reach C0 = A (1 - (1 - K/A)^T); feasibility gate tau_NED = 0.60; drift.
- `analysis.ers`: Estimator Reliability Score (accuracy against a pre-registered effect,
  interval coverage, Kish overlap; admissible iff ERS >= 0.9 and no zero condition).

Changed behaviour
- GUF (R1): the third term is the bandwidth violation V_bw, not the CCM, so latency is no
  longer counted twice; the full CCM stays the feasibility constraint. Optional fourth term
  w4 NED with extended defaults (0.48, 0.16, 0.16, 0.20).
- Certification gate (A1): certified only when the lower bound (5th percentile) of the
  bootstrap interval of the BCS reaches 0.9; a point pass whose interval crosses 0.9 is
  "marginal" (`guf.bcs_gate`, `Certifier`). Consequence: S4 on OBD is marginal (point 0.9332,
  lower bound 0.877) and FG-TS is UNCERTIFIED (it was C1 under the point rule).
- Removed (R2): `guf.bcs_extended` and the fourth CCM-based BCS condition c4.
- MPO (R3): the change-point threshold is h_t = sqrt(2 ln t / W), W = 100, for every
  algorithm; `lam` is ignored. The FG-TS MPO rows were re-run (`experiments/mpo_rerun_fgts.py`).

Instrumentation and reporting
- Payload bytes and memory per decision (A2): `experiments/run_resource_profile.py`, with an
  injected bandwidth-violation test.
- Mandatory hardware and regime manifest (A4): every study writes `manifest.json`; `regimes`
  is a study key.
- Regional fairness diagnostic (A6): `guf.regional_dispersion`.
- `experiments/run_latency.py --missing` records the measuring machine per row.

New experiments
- `h4_ned_ers.py` (H4a, H4b), `s6_slate_replay.py` (A5, slate setting S6 with position-aware
  replay), `ncr_bound_figure.py` (A7), `s4_bcs_lower_bound.py`, `kuairec_bcs_lower_bound.py`,
  `bcs_error_rates.py` (false-pass and false-fail rates of the gate), `verdict_reversals.py`,
  `h1_comparability_234.py`.

Full Open Bandit Dataset runs (cleaned Fix 1 to 5 caches)
- `h4_ned_ers.py` reads `clean_random.npz` / `clean_bts.npz` when present and uses a
  memory-light OPE path (`ope.prepare_stationary`, `estimate_prepared`, `bootstrap_prepared`,
  `item_position_tables`; equal to the dense path, tested). H4a refuted on the full log,
  H4b supported.
- `s6_slate_replay.py`: block replay (equal in distribution to the row-by-row loop),
  resumable, Holm correction against B0.
- `s4_add_b5.py`, `s4_b5_pooled.py`: B5 Greedy on the S4 replay (uniform and pooled streams)
  and Tier 1; the S4 gate over seven algorithms (point 0.933, lower bound 0.816: marginal).
- `obd_preprocessing/rebuild_stream_pooled.py` rebuilds the pooled cache exactly.
- `guf_anchor_check.py`: w1 = 0.62 (the 62.0% anchor) gives the same rankings as w1 = 0.6.

Tests: 173 (171 passed, 2 skipped on Python 3.13) (docs/test_report_1.4.0.txt).

## 1.3.0

- Normalised GUF: the regret term is NCR = R / R_rand (`mab_benchmark.analysis.ncr`);
  every environment provides `expected_random_regret()`.
- The BCS is a setting-level gate (`guf.bcs_gate`), not a constraint on a policy.
- Replay settings: `BCSCalculator.compute_replay` adds the replay-integrity condition
  c_R, the starvation rule and the bias-free Tier 1 requirement; `mab_benchmark.replay`
  provides the replayer and the diagnostics.
- Bias-free S4 Tier 1 environments: `OBDCalibratedBandit` and `KuaiRecBandit`.
- Off-policy evaluation with the seven Open Bandit Pipeline estimators
  (`mab_benchmark.analysis.ope`), native backend equal to obp 0.5.7.
- The Certifier gates on BCS_R and refuses C3 to a starved algorithm.
- Plug-in registry with entry points, YAML/JSON studies (`mab_benchmark.study`) and
  the `mab-benchmark` command line.
- New algorithms: KL-UCB, sliding-window Thompson sampling, LinTS, Lin; FG-TS moved
  into `mab_benchmark.algorithms` (identical code; the old module is a shim).
- Packaging for PyPI as `mab-benchmark`; CI on Python 3.10 to 3.13, an obp-equality
  job on Python 3.10, distribution and documentation builds.
- Unchanged: environments, baselines, SEED_TABLE and stream layout 1.2.0, so 1.2.0
  results reproduce exactly.

## 1.2.0

Independent random streams per run (stream layout 1.2.0), the S4 bridge on the Open
Bandit Dataset, Layers 2 and 6, certification and the leaderboard.
