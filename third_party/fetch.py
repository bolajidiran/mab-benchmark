"""third_party/fetch.py: recreate the third-party trees used by the re-runs of published
comparisons, at the exact commits the thesis used (needs git and internet, once).

The repository commits only `ope-ts-recsys-2025` (MIT). The other repositories state no
licence (or, for kNNBandit, are not needed to run anything), so they are not redistributed:
anyone reproducing the thesis runs this script once, after which every experiment runs
offline. The author's machine already holds the local copies.

    python third_party/fetch.py            # fetch every missing tree
    python third_party/fetch.py --check    # report what is present
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = json.loads((HERE / "manifest.json").read_text())


def present(name):
    return (HERE / name).exists() and any((HERE / name).iterdir())


def fetch(name, spec):
    dst = HERE / name
    tmp = HERE / f"_{name}_clone"
    if tmp.exists():
        shutil.rmtree(tmp)
    subprocess.run(["git", "clone", "--quiet", spec["url"], str(tmp)], check=True)
    subprocess.run(["git", "-C", str(tmp), "checkout", "--quiet", spec["commit"]], check=True)
    if spec.get("patch"):
        subprocess.run(["git", "-C", str(tmp), "apply", str(HERE / spec["patch"])], check=True)
    shutil.rmtree(tmp / ".git", ignore_errors=True)
    for d in spec.get("drop", []):
        shutil.rmtree(tmp / d, ignore_errors=True)
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    for name, spec in M.items():
        ok = present(name)
        print(f"{name:28s} {'present' if ok else 'MISSING'}  ({spec['licence']})")
        if not ok and not a.check:
            fetch(name, spec); print(f"  fetched {spec['url']} @ {spec['commit'][:7]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
