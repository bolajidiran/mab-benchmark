"""slr_statistics.py: recompute, without Excel, every count of the "Summary" sheet of the
234-study extraction workbook (data/SLR_Data_Extraction_234_MAB_26Oct2026.xlsx).

The Summary sheet holds live Excel formulas over the "Extraction 234" sheet (COUNTIF with
wildcards, COUNTA). This script reads each formula, evaluates it on the extraction rows in
Python with the same wildcard semantics (case-insensitive, * and ?), and compares the result
with the value Excel cached when the workbook was last saved. The counts that the thesis uses
(for example cumulative regret as the primary metric in 145 of 234 studies, significance tests
in 50, the baseline frequencies of the H1 test) are rows of this table.
Output: slr/out/slr_summary.csv (label, formula, count, share, cached value, match)
"""
import fnmatch
import re
import sys
from pathlib import Path

import openpyxl
import pandas as pd

HERE = Path(__file__).resolve().parent
WB = HERE / "data" / "SLR_Data_Extraction_234_MAB_26Oct2026.xlsx"


def col_values(ws, col, r0, r1):
    return [ws[f"{col}{r}"].value for r in range(r0, r1 + 1)]


def countif(vals, crit):
    crit = crit.strip('"')
    pat = crit.lower()
    return sum(1 for v in vals if v is not None and fnmatch.fnmatchcase(str(v).lower(), pat))


def evaluate(formula, ext):
    f = formula.lstrip("=")
    def rng(m):
        return col_values(ext, m.group(1), int(m.group(2)), int(m.group(4)))
    total = 0
    for sign, term in re.findall(r'([+-]?)\s*(COUNTIF\([^,]*,"[^"]*"\)|COUNTA\([^)]*\))', f):
        cell = re.search(r"'Extraction 234'!([A-Z]+)(\d+):([A-Z]+)(\d+)", term)
        vals = rng(cell)
        if term.startswith("COUNTA"):
            v = sum(1 for x in vals if x not in (None, ""))
        else:
            crit = term.split(",", 1)[1].rstrip(")")
            v = countif(vals, crit)
        total += -v if sign == "-" else v
    return total


def main():
    wb_f = openpyxl.load_workbook(WB)                 # formulas
    wb_v = openpyxl.load_workbook(WB, data_only=True)  # values Excel cached
    ext = wb_f["Extraction 234"]
    sf, sv = wb_f["Summary"], wb_v["Summary"]
    rows, section = [], ""
    for r in range(1, sf.max_row + 1):
        a, b = sf.cell(r, 1).value, sf.cell(r, 2).value
        if a and not (isinstance(b, str) and b.startswith("=")):
            section = a
            continue
        if isinstance(b, str) and b.startswith("="):
            n = evaluate(b, ext)
            cached = sv.cell(r, 2).value
            rows.append({"section": section, "label": a, "count": n, "share_of_234": round(n / 234, 4),
                         "excel_cached": cached, "match": (cached is None) or (int(cached) == n), "formula": b})
    df = pd.DataFrame(rows)
    out = HERE / "out"; out.mkdir(exist_ok=True)
    df.to_csv(out / "slr_summary.csv", index=False)
    bad = df[~df["match"]]
    print(f"{len(df)} counts recomputed; {len(bad)} differ from the cached Excel values")
    if len(bad):
        print(bad[["label", "count", "excel_cached"]].to_string(index=False))
    key = df[df.label.isin(["Cumulative regret"])]
    print(key[["section", "label", "count", "share_of_234"]].to_string(index=False))
    return 1 if len(bad) else 0


if __name__ == "__main__":
    sys.exit(main())
