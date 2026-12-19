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
fig = plt.figure(figsize=(3.5, 3.55))
gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1], hspace=0.62, wspace=0.42)
ax = fig.add_subplot(gs[0, :])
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
ax.text(-0.15, 1.06, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=9)

steps = sorted(per_seed.steps.unique())
for k, (col, lab, letter) in enumerate((("psnr", "PSNR (dB)", "(b)"), ("lesion_mae", "Lesion MAE", "(c)"))):
    a = fig.add_subplot(gs[1, k])
    for seed, g in per_seed.groupby("seed"):
        a.plot(g.steps, g[col], color=ORANGE, alpha=0.35, lw=0.8, marker=".", ms=3)
    m = per_seed.groupby("steps")[col].mean()
    a.plot(m.index, m.values, color=ORANGE, lw=1.6, marker="o", ms=4, mec="k", mew=0.5)
    a.axvline(5, color=GREY, lw=0.7, ls=":")
    a.set_xscale("log")
    a.set_xticks(steps)
    a.set_xticklabels([str(v) for v in steps])
    a.minorticks_off()
    a.set_xlabel("Sampling steps")
    a.set_ylabel(lab)
    a.margins(y=0.12)
    a.text(-0.34, 1.06, letter, transform=a.transAxes, fontweight="bold", fontsize=9)
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
print("saved", out)
