"""prepare.py: the start of the S4 data pipeline, from the raw Open Bandit Dataset if it is on
this machine, else from the cleaned caches committed in data/obd_clean/.

  raw present (open_bandit_dataset/random/all/all.csv and bts/all/all.csv, or MAB_OBD_RAW):
      runs step1_fix5_integrity.py (Fix 5: integrity checks, duplicate removal) and checks that
      the cleaned arrays equal the committed ones (data/obd_clean/clean_*.npz);
  raw absent:
      copies data/obd_clean/clean_*.npz and user_vocab_*.json into obd_preprocessing/cache/.
Either way the next steps (step2 to step5) then run unchanged.

    python obd_preprocessing/prepare.py [--variant keep_duplicates] [--force-clean]
"""
import argparse
import json
import shutil
import subprocess
import sys

import numpy as np

import common as C

KEYS = ("ts", "item", "pos", "click", "pscore", "user")


def raw_present():
    return all((C.RAW_DIR / p / C.CAMPAIGN / f"{C.CAMPAIGN}.csv").exists() for p in C.POLICIES)


def compare():
    out = {}
    for p in C.POLICIES:
        a, b = np.load(C.CACHE_DIR / f"clean_{p}.npz"), np.load(C.CLEAN_DIR / f"clean_{p}.npz")
        out[p] = {k: bool(np.array_equal(a[k], b[k])) for k in KEYS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="main", choices=C.VARIANTS)
    ap.add_argument("--force-clean", action="store_true", help="use the committed caches even if the raw logs exist")
    a = ap.parse_args()
    if raw_present() and not a.force_clean:
        cmd = [sys.executable, str(C.HERE / "step1_fix5_integrity.py")] + (["--keep-duplicates"] if a.variant != "main" else [])
        subprocess.run(cmd, check=True)
        if a.variant == "main":
            res = compare()
            ok = all(all(v.values()) for v in res.values())
            print("cleaned arrays equal to data/obd_clean:", ok, json.dumps(res))
            if not ok:
                sys.exit("the cleaned arrays differ from the committed caches; inspect before continuing")
        return
    if a.variant != "main":
        sys.exit("the keep_duplicates sensitivity variant needs the raw logs (open_bandit_dataset/)")
    for f in ("clean_random.npz", "clean_bts.npz", "user_vocab_random.json", "user_vocab_bts.json"):
        shutil.copy2(C.CLEAN_DIR / f, C.CACHE_DIR / f)
    print("raw logs not found: using the committed cleaned caches from", C.CLEAN_DIR)


if __name__ == "__main__":
    main()
