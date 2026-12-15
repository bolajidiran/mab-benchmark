#!/usr/bin/env python
"""
compare_results.py: compare the results of a fresh run (python run_all.py --fresh, which writes to
reproduction/) with the results committed in this repository.

    python compare_results.py reproduction            writes reproduction/COMPARISON.md

Only files that the fresh run rewrote are compared (run_all.py seeds reproduction/ with the
committed files and records the start time in reproduction/START). For JSON and CSV files every
number is compared with a relative tolerance (default 1e-6); fields that measure time, memory or
the machine (latency, seconds, timestamps, host, versions, paths) are reported but not judged,
because they differ from machine to machine by design. Images and text reports are not compared.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
FAMILIES = {"results": REPO / "experiments" / "results", "obd_outputs": REPO / "obd_preprocessing" / "outputs",
            "reruns": REPO / "experiments" / "reruns" / "results",
            "saito_outputs": REPO / "validation" / "saito2020" / "outputs", "root": REPO}
MACHINE = re.compile(r"(latency|_ms\b|\bms\b|_us\b|second|seconds|_sec|time|elapsed|wall|date|timestamp|host|platform|"
                     r"python|version|numpy|scipy|pandas|path|file|memory|_mb\b|rss|peak|cpu|machine|ccm|throughput|"
                     r"per_round|duration|started|finished)", re.I)
MACHINE_FILES = re.compile(r"(latency|resource_profile|pytest|meta\.json$|selftest)", re.I)


def flatten(x, prefix=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, x


def num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    return None


def close(a, b, rtol):
    if a is None or b is None:
        return a == b
    if math.isnan(a) and math.isnan(b):
        return True
    return math.isclose(a, b, rel_tol=rtol, abs_tol=rtol * 1e-3)


def compare_json(new, ref, rtol):
    A = dict(flatten(json.loads(new.read_text(encoding="utf-8"))))
    B = dict(flatten(json.loads(ref.read_text(encoding="utf-8"))))
    diffs, machine = [], 0
    for k in sorted(set(A) | set(B)):
        if MACHINE.search(k):
            machine += 1
            continue
        a, b = A.get(k, "<missing>"), B.get(k, "<missing>")
        na, nb = num(a), num(b)
        same = close(na, nb, rtol) if (na is not None and nb is not None) else (a == b)
        if not same:
            diffs.append((k, a, b))
    return diffs, machine


def compare_csv(new, ref, rtol):
    """Compare two tables cell by cell; when they differ, compare again with the rows sorted, since
    parallel and resumable stages may write the same rows in a different order."""
    import pandas as pd
    A, B = pd.read_csv(new), pd.read_csv(ref)
    diffs, machine = _compare_frames(A, B, rtol)
    if diffs and A.shape == B.shape and set(A.columns) == set(B.columns):
        cols = [c for c in A.columns if not MACHINE.search(str(c))]
        key = lambda F: F[cols].apply(lambda col: col.map(str)).agg("|".join, axis=1)
        As = A.loc[key(A).sort_values(kind="stable").index].reset_index(drop=True)
        Bs = B.loc[key(B).sort_values(kind="stable").index].reset_index(drop=True)
        d2, m2 = _compare_frames(As, Bs, rtol)
        if len(d2) < len(diffs):
            return d2, m2
    return diffs, machine


def _compare_frames(A, B, rtol):
    import numpy as np
    import pandas as pd
    diffs, machine = [], 0
    if A.shape[0] != B.shape[0]:
        diffs.append(("<rows>", A.shape[0], B.shape[0]))
    n = min(A.shape[0], B.shape[0])
    for c in sorted(set(A.columns) | set(B.columns)):
        if MACHINE.search(str(c)):
            machine += 1
            continue
        if c not in A or c not in B:
            diffs.append((f"<column {c}>", c in A, c in B))
            continue
        a, b = A[c].iloc[:n], B[c].iloc[:n]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            av, bv = a.to_numpy(float), b.to_numpy(float)
            ok = np.isclose(av, bv, rtol=rtol, atol=rtol * 1e-3, equal_nan=True)
            if not ok.all():
                i = int(np.argmin(ok))
                diffs.append((f"{c}[row {i}] ({int((~ok).sum())} cells)", av[i], bv[i]))
        else:
            ok = (a.astype(str).to_numpy() == b.astype(str).to_numpy()) | (a.isna().to_numpy() & b.isna().to_numpy())
            if not ok.all():
                i = int(np.argmin(ok))
                diffs.append((f"{c}[row {i}] ({int((~ok).sum())} cells)", a.iloc[i], b.iloc[i]))
    return diffs, machine


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fresh", nargs="?", default=str(REPO / "reproduction"))
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--quick", action="store_true", help="a --quick run: differences are expected (fewer runs)")
    a = ap.parse_args()
    fresh = Path(a.fresh).resolve()
    start = float((fresh / "START").read_text()) if (fresh / "START").exists() else 0.0
    rows = {"identical": [], "different": [], "machine": [], "not compared": [], "new": []}
    detail = []
    for fam, ref_dir in FAMILIES.items():
        d = fresh / fam
        if not d.exists():
            continue
        files = [d / f for f in __import__("run_all").ROOT_FILES] if fam == "root" else sorted(d.rglob("*"))
        for f in files:
            if not f.is_file() or f.stat().st_mtime <= start or "_cache" in f.parts:
                continue
            rel = f.relative_to(d)
            ref = ref_dir / rel
            name = f"{fam}/{rel.as_posix()}"
            if not ref.exists():
                rows["new"].append(name); continue
            if f.suffix not in (".json", ".csv"):
                rows["not compared"].append(name); continue
            if MACHINE_FILES.search(f.name):
                rows["machine"].append(name); continue
            try:
                diffs, _ = (compare_json if f.suffix == ".json" else compare_csv)(f, ref, a.rtol)
            except Exception as e:                     # unreadable or malformed file
                diffs = [("<error>", repr(e), "")]
            if diffs:
                rows["different"].append(name)
                detail.append((name, diffs))
            else:
                rows["identical"].append(name)
    L = ["# Comparison of a fresh run with the committed results", "",
         f"Fresh run: `{fresh}`  ", f"Compared on {time.strftime('%Y-%m-%d %H:%M')}; relative tolerance {a.rtol:g}.", ""]
    if a.quick:
        L += ["**This was a --quick run (short settings). Differences are expected; the "
              "comparison only shows that every stage ran and wrote its files.**", ""]
    L += ["| Outcome | Files |", "|---|---|"]
    labels = {"identical": "equal to the committed result (numbers within tolerance)",
              "different": "different from the committed result",
              "machine": "machine-dependent (timing or memory), not judged",
              "not compared": "image or text report, not compared", "new": "no committed counterpart"}
    for k, lab in labels.items():
        L.append(f"| {lab} | {len(rows[k])} |")
    for k, lab in labels.items():
        if rows[k]:
            L += ["", f"## {lab[0].upper() + lab[1:]}", ""] + [f"- `{n}`" for n in rows[k]]
    if detail:
        L += ["", "## First differences in each file", ""]
        for name, diffs in detail:
            L.append(f"### `{name}` ({len(diffs)} fields)")
            L += [f"- `{k}`: fresh {x!r}, committed {y!r}" for k, x, y in diffs[:8]]
            L.append("")
    out = fresh / "COMPARISON.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{len(rows['identical'])} equal, {len(rows['different'])} different, {len(rows['machine'])} machine-dependent, "
          f"{len(rows['not compared'])} not compared, {len(rows['new'])} new; see {out}")


if __name__ == "__main__":
    sys.path.insert(0, str(REPO))
    main()
