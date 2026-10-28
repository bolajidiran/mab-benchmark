# Datasets

**Open Bandit Dataset (S4 Tier 2, S6, H4).** Saito et al. (2021), ZOZOTOWN, licence CC BY 4.0,
released with the Open Bandit Pipeline at <https://github.com/st-tech/zr-obp>. The cleaned logs
that every S4, S6 and H4 experiment reads (Fixes 1 to 5 of Chapter Three applied to `random/all`
and `bts/all`) are committed in `data/obd_clean/` (about 120 MB), so these experiments run without
a download. The raw logs (11 GB) are needed only to rebuild the cleaned logs from scratch, for the
keep-duplicates sensitivity variant and for the Saito et al. validity check: download the full
dataset into `open_bandit_dataset/` and `python run_all.py` picks it up.

**KuaiRec (S4 Tier 1, bias-free).** C. Gao et al. (2022), CIKM, licence CC BY-SA 4.0.
The 25 MB `kuairec_dataset/small_matrix_compact.npz` that `S4_kuairec` reads is committed
(a CC BY-SA 4.0 derivative); to rebuild it, extract `KuaiRec.zip` from
<https://zenodo.org/records/18164998> into `kuairec_dataset/` and run
`python experiments/kuairec_compact.py`. The environment draws 80
videos (seed 2026) observed for at least 99% of users and defines a click as a watch
ratio of at least 2.0. The raw KuaiRec files are not committed.

**Synthetic settings** need no data.

**Published re-runs.** The Open Bandit Pipeline fork of Jeunen (2025) is vendored in
`third_party/ope-ts-recsys-2025/` (MIT). The code of Pires et al. (2025) and Izri et al. (2026),
and the MovieLens 100K data inside it, carry no redistribution licence and are not committed:
`python third_party/fetch.py` clones them at the pinned commits. See `data/MANIFEST.json` and
`REPRODUCE.md`.
