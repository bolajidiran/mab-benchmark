# third_party

Code by other authors that the thesis re-runs or builds on, pinned to the commits used
(`manifest.json`).

| Folder | Licence | In git | Used by |
|---|---|---|---|
| `ope-ts-recsys-2025/` | MIT | yes (trimmed, see `VENDORED.md`) | H4 (obp policies), Jeunen (2025) re-run, OBD 10,000-row sample |
| `exploit-over-explore/` | none stated | no (local copy) | Pires et al. (2025) re-run; ML-100k inside `1-datasets/` (GroupLens: no redistribution) |
| `Stochastic-linear-bandits/` | none stated | no (local copy) | Izri, Groz and Maniu (2026) re-run, with its bundled datasets |
| `Con-Duel/` | none stated | no (local copy) | S. Yang et al. (2024): kept to document that the released code cannot run |
| `kNNBandit/` | MPL-2.0 | no (local copy) | Sanz-Cruzado et al. (2019): kept for reference; needs a Java build |

A repository that states no licence is "all rights reserved", so it is not republished
here. To recreate the local copies on another machine, run `python third_party/fetch.py`
once (internet and git needed); it clones each repository at its pinned commit, applies
`patches/exploit-over-explore_seed_cpu.patch` (the seed is read from `RERUN_SEED` and the
code runs on CPU), and drops the authors' stored outputs.
