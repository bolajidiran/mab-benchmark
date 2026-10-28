# KuaiRec (small matrix)

`small_matrix_compact.npz` holds the three columns of KuaiRec 2.0's `small_matrix.csv` that the
experiments read (`user_id`, `video_id`, `watch_ratio`; 4,676,570 rows), written by
`experiments/kuairec_compact.py`. It is the fully observed user-item matrix behind H3, Tier 1 of
the S4 bridge and the BCS lower bounds.

Source: Gao, C., et al. (2022).
KuaiRec: A fully-observed dataset and insights for evaluating recommender systems. *Proceedings of
CIKM 2022*. https://kuairec.com (Zenodo record 18164998). Licence: CC BY-SA 4.0; the compact file is
a derivative and is shared under the same licence.

To rebuild it from the original download, extract `KuaiRec.zip` into this folder (so that
`small_matrix.csv` lies somewhere below it) and run `python experiments/kuairec_compact.py`. The raw files are not committed
(406 MB).
