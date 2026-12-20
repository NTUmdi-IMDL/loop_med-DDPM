"""Fig. 3 of the EMBC paper: (a) test PSNR vs. computation per volume; (b, c) effect of the number of sampling steps.
Inputs: test_scores.csv and bench.csv written by tools/paper_eval.py; baseline PSNR from the lab's WMH test table."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

scores, bench, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
BASE_PSNR = {"Med-DDPM": 25.5286, "cWDM": 25.7620, "AsynDiff": 25.2324}          # WMH test set (n = 110), same evaluation code
s = pd.read_csv(scores)
b = pd.read_csv(bench)
ours = s[s.model == "ours"]
per_seed = ours.groupby(["seed", "steps"])[["psnr", "lesion_mae"]].mean().reset_index()

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.5, 1.75))
ORANGE, GREY = "#D55E00", "#6B6B6B"
tf = dict(zip(b.model.str.split(" ").str[0], b.TFLOPs_per_volume))
sec = dict(zip(b.model.str.split(" ").str[0], b.sec_per_volume)); sec["AsynDiff"] = 19.0  # A100
o5 = per_seed[per_seed.steps == 5]
pts = [("Med-DDPM", tf["Med-DDPM"], BASE_PSNR["Med-DDPM"], GREY, "s", None),
       ("cWDM", tf["cWDM"], BASE_PSNR["cWDM"], GREY, "D", None),
       ("AsynDiff", 232.4, BASE_PSNR["AsynDiff"], GREY, "^", None),       # patch-based; cost from its own run (A100)
       ("Ours", tf["Ours"], o5.psnr.mean(), ORANGE, "o", o5.psnr.std(ddof=1) if len(o5) > 1 else None)]
for name, x, y, c, m, e in pts:
    ax.errorbar(x, y, yerr=e, fmt=m, ms=6, color=c, mec="k" if name == "Ours" else c, mew=0.6, capsize=2, zorder=3)
    lab = f"{name}\n{x:,.0f} TFLOPs, {sec[name.split()[0]]:.1f} s" + ("$^{\\dagger}$" if name == "AsynDiff" else "") if name != "Ours" else f"{name}\n{x:.1f} TFLOPs, {sec['Ours']:.2f} s"
    off, va = {"Ours": ((8, 0), "center"), "cWDM": ((-8, 4), "bottom"), "Med-DDPM": ((8, -6), "top"), "AsynDiff": ((-9, 0), "center")}[name]
    ax.annotate(lab, (x, y), xytext=off, textcoords="offset points",
                ha="left" if name in ("Ours", "Med-DDPM") else "right", va=va, fontsize=7,
                color="#A04000" if name == "Ours" else "#333333")
ax.set_xscale("log")
ax.set_xlim(2, 2e4)
ax.set_xticks([10, 100, 1000, 10000])
ax.set_xticklabels(["10", "100", "1k", "10k"])
lo, hi = min(p[2] for p in pts), max(p[2] for p in pts)
ax.set_ylim(lo - 0.6, hi + 0.45)
ax.set_xlabel("Computation per volume (TFLOPs, log scale)")
ax.set_ylabel("PSNR (dB)")

fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
print("saved", out)
