"""h1_post_234.py: table values and Figure 4.4 for the H1 test re-parameterised to the
234-study SLR (results/h1_comparability_234.json, results/h1_studies_234.csv).

    python h1_post_234.py [OUT_JSON] [FIG_DIR]
Defaults: results/h1_post_234.json and results/figures/ (fig4_h1_comparability_234.png)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import thesis_figures as TF

RES = Path(__import__("os").environ.get("MAB_RESULTS_DIR", Path(__file__).resolve().parent / "results"))
h = json.loads((RES / "h1_comparability_234.json").read_text())
d = pd.read_csv(RES / "h1_studies_234.csv"); pairs = [c for c in d.columns if "~" in c]
order = ["U", "F", "F1", "F5", "F10", "F30", "F30T"]
rows = {}
for x in order:
    p = h["protocols"][x]
    rows[x] = {"C": p["C"], "pairs": p["share_pairs_compared"], "A": TF._conditional_agreement(d[d.protocol == x], pairs),
               "acc": p["accuracy_vs_truth"]}
    if x != "U":
        t = h["tests_U_vs"][x]
        rows[x].update({"delta": t["delta"], "lo": t["ci95"][0], "hi": t["ci95"][1], "p": t["p_perm_one_sided"],
                        "wp": t["wilcoxon_pairs_p"], "sup": t["H1_supported"]})
out = {"rows": rows, "pre": h["pre_registration"]}
out_json = Path(sys.argv[1]) if len(sys.argv) > 1 else RES / "h1_post_234.json"
out_json.write_text(json.dumps(out, indent=1))
# figure (same design as thesis_figures.fig_h1, 234 inputs)
TF.RES = RES
tmpdir = Path(sys.argv[2]) if len(sys.argv) > 2 else RES / "figures"
tmpdir.mkdir(parents=True, exist_ok=True)
def fig(outdir):
    import matplotlib.pyplot as plt
    C = [rows[x]["C"] for x in ["U", "F30T", "F30", "F10", "F5", "F1", "F"]]
    A = [rows[x]["A"] for x in ["U", "F30T", "F30", "F10", "F5", "F1", "F"]]
    labels = ["U", "F30T", "F30", "F10", "F5", "F1", "F"]
    f, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.45})
    TF._bars(a1, labels, [C, A], ["C, pre-registered (compares AND agrees)", "agreement when both compare (exploratory)"])
    a1.set_ylim(0, 1.25); a1.set_ylabel("share of study pairs"); a1.legend(loc="upper right", fontsize=6.5)
    ps = labels[1:]
    dl = [rows[x]["delta"] for x in ps]; lo = [rows[x]["lo"] for x in ps]; hi = [rows[x]["hi"] for x in ps]
    yy = np.arange(len(ps))[::-1]
    a2.errorbar(dl, yy, xerr=[np.array(dl) - lo, np.array(hi) - dl], fmt="o", color=TF.PAL[0], ms=4, capsize=2, lw=1)
    a2.axvline(0.10, color=TF.INK2, ls="--", lw=0.8); a2.axvline(0, color=TF.INK2, lw=0.6)
    a2.set_ylim(-0.5, yy.max() + 1.1)
    a2.text(0.12, yy.max() + 0.45, "minimum meaningful Δ = 0.10", fontsize=6.5, color=TF.INK2, va="bottom")
    a2.set_xlim(-0.05, 1.05); a2.set_yticks(yy); a2.set_yticklabels([f"U − {x}" for x in ps], fontsize=7.5)
    a2.set_xlabel("Δ = C(U) − C(P), 95% bootstrap interval"); a2.grid(axis="y", visible=False)
    TF._save(f, outdir, "fig4_h1_comparability_234.png")
fig(tmpdir)
print(json.dumps({k: {kk: round(v, 3) if isinstance(v, float) else v for kk, v in r.items()} for k, r in rows.items()}, indent=0))
