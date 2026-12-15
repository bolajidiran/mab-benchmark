# mab_benchmark 1.4.0: additions of 9 December 2026

Copy the `experiments/` folder over the release-1.4.0 working copy. Nothing in the package changes; these are new runs and outputs used in the 09122026 thesis manuscript.

- `run_latency_single_machine.py` re-times every algorithm in every profiled cell on one machine (same protocol as `run_latency.py`), removing the laptop/workstation mix of the 1.4.0 release. Output: `results/latency_profile_single_machine.csv`, `results/latency_meta_single_machine.json`.
- `results/tables/table_pareto_single_machine.csv`: Pareto front and GUF sweep on S1, S3 and S4 synthetic with single-machine latency; every synthetic setting now has one ranking across w1 = 0.4 to 0.8 (Thesis Tables 4.11 and 4.12).
- `bcs_error_rates_30runs.py` reruns the gate error-rate study at 30 runs per algorithm (the release used 10). The K = 20 instances finished (10 instances, 50 settings, cache in `results/bcs_err_cache_30`); summarise with `python summarise_bcs_cache.py results/bcs_err_cache_30 20`. Lower-bound rule: false passes 0/10, false fails 16/40 (0.40), against 27/39 (0.69) at 10 runs. The K = 50 instances were not run (c3 caps the BCS below 0.9 at K = 50).
- `results/figures_thesis/`: Figures 4.1, 4.2 and 4.5 of the thesis.
