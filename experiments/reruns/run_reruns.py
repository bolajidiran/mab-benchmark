"""run_reruns.py: re-run five corpus studies with released code under the thesis protocol
(Chapter Four, Table 4.24). Cross-platform (Windows and Linux), resumable per seed.

  pires   Pires et al. (2025), ML-100k, NDCG@20; their code at the pinned commit with the
          seed read from RERUN_SEED (third_party/patches); 30 seeds.
  jeunen  Jeunen (2025), counterfactual inference under Thompson sampling; their modified
          obp (vendored, MIT); 30 seeds, each a new environment, logs and target policy.
  izri    Izri, Groz and Maniu (2026), sketched linear bandits; their code and data;
          30 seeds per dataset (MNIST, Movielens, Steam, Yahoo, Amazon).
  conduel S. Yang et al. (2024) and knn Sanz-Cruzado et al. (2019): checked, not runnable
          (missing files; Java build and Zenodo data); the check is recorded.
Then analyse_reruns.py writes results/rerun_verdicts.json (paired Wilcoxon, Holm).

Results: experiments/reruns/results/ (committed); working folders: experiments/reruns/work/.
Needs the local third-party copies (python third_party/fetch.py on a new machine).

    python run_reruns.py                      # everything
    python run_reruns.py --only pires --seeds 30
    python run_reruns.py --only izri --datasets MNIST Movielens Steam
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TP = REPO / "third_party"
RES = Path(os.environ.get("MAB_RERUN_RESULTS", HERE / "results"))
WORK = HERE / "work"
PY = sys.executable


def need(path, what):
    if not Path(path).exists():
        sys.exit(f"missing {path} ({what}); run: python third_party/fetch.py")


def pires(seeds):
    src = TP / "exploit-over-explore"
    need(src / "src", "Pires et al. code"); need(src / "1-datasets" / "ml-100k", "ML-100k inside the Pires repository")
    (RES / "pires_runs").mkdir(parents=True, exist_ok=True)
    for s in range(seeds):
        out = RES / "pires_runs" / f"seed_{s}.json"
        if out.exists():
            continue
        d = WORK / "pires" / f"seed_{s}"
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(src / "src", d / "src"); shutil.copytree(src / "1-datasets", d / "1-datasets")
        env = dict(os.environ, RERUN_SEED=str(s))
        t0 = time.time()
        with open(d / "als.log", "w") as f:
            subprocess.run([PY, "-W", "ignore", "src/scripts/not_incremental/main.py", "--algorithms", "als",
                            "--datasets", "ml-100k"], cwd=d, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
        with open(d / "inc.log", "w") as f:
            subprocess.run([PY, "-W", "ignore", "src/scripts/incremental/main.py", "--algorithms", "all", "--datasets", "ml-100k",
                            "--embeddings", "als", "--contexts", "item_mean"], cwd=d, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
        r = subprocess.run([PY, "-W", "ignore", str(HERE / "pires_ndcg.py"), str(d)], capture_output=True, text=True, check=True)
        out.write_text(r.stdout.strip().splitlines()[-1])
        shutil.rmtree(d, ignore_errors=True)                         # 2-experiments is large; keep only the NDCG
        print(f"pires seed {s}: {out.read_text()} ({time.time() - t0:.0f} s)", flush=True)


def jeunen(seeds, n_test=2000, n_truth=20000):
    (RES / "jeunen_runs").mkdir(parents=True, exist_ok=True)
    for s in range(seeds):
        out = RES / "jeunen_runs" / f"seed_{s}.json"
        if not out.exists():
            subprocess.run([PY, "-W", "ignore", str(HERE / "r004_jeunen.py"), str(s), str(n_test), str(n_truth), str(out)], check=True)


def izri(datasets, seeds, T=500, max_seconds=None):
    repo = TP / "Stochastic-linear-bandits"
    need(repo / "algorithms", "Izri et al. code")
    (RES / "izri_runs").mkdir(parents=True, exist_ok=True)
    for ds in datasets:
        cmd = [PY, "-W", "ignore", str(HERE / "r162_izri.py"), ds, str(seeds), str(T), str(RES / "izri_runs" / f"{ds}.json"), str(repo)]
        try:
            subprocess.run(cmd, check=True, timeout=max_seconds)
        except subprocess.TimeoutExpired:
            print(f"izri {ds}: stopped after {max_seconds} s; re-run to resume", flush=True)


def not_runnable():
    rows = {}
    cd = TP / "Con-Duel"
    if cd.exists():
        missing = [f for f in ("utils.py", "R_ConUCB.py", "index_list_50_50k.npy", "synthetic10") if not (cd / f).exists()]
        rows["Yang2024_ConDuel"] = {"commit": "4fc8c94", "missing": missing, "runnable": not missing}
    kn = TP / "kNNBandit"
    if kn.exists():
        rows["SanzCruzado2019_kNNBandit"] = {"commit": "ba26130", "runnable": False,
                                            "reason": "Java project built with Maven (Central needed) and Deezer data on Zenodo"}
    (RES / "not_runnable.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["pires", "jeunen", "izri", "check", "analyse"])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--datasets", nargs="*", default=["MNIST", "Movielens", "Steam", "Yahoo", "Amazon"])
    ap.add_argument("--izri-max-seconds", type=int, default=None, help="stop each Izri dataset after this long (resumable)")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if "jeunen" in a.only: jeunen(a.seeds)
    if "pires" in a.only: pires(a.seeds)
    if "izri" in a.only: izri(a.datasets, a.seeds, max_seconds=a.izri_max_seconds)
    if "check" in a.only: not_runnable()
    if "analyse" in a.only:
        subprocess.run([PY, str(HERE / "analyse_reruns.py")], check=True)


if __name__ == "__main__":
    main()
