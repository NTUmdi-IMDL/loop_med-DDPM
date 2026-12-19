"""Fig. 2: qualitative comparison on two WMH test cases (median PSNR of our model, and the largest lesion load).
Usage: python fig2_qualitative.py <data_root> <pred_ours_dir> <pred_meddpm_dir> <scores.csv> <out.pdf>"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

root, p_ours, p_med, scores, out = map(Path, sys.argv[1:6])
s = pd.read_csv(scores)
o = s[(s.model == "ours") & (s.seed == 42) & (s.steps == 5)].set_index("case")
med = s[(s.model == "meddpm")].set_index("case")
common = o.index.intersection(med.index)
o = o.loc[common]
case_med = o.psnr.sub(o.psnr.median()).abs().idxmin()           # median-PSNR case (rule fixed before looking)
case_les = o.lesion_vox.idxmax()                                # largest lesion load
cases = [(case_med, "Median case"), (case_les, "Largest lesion load")]
if case_les == case_med:
    cases = cases[:1]

L = lambda k, c: np.load(root / "prep" / "test" / k / f"{c}.npy")
P = lambda d, c: np.load(d / f"{c}.npy").astype(np.float32)
to_u = lambda v: (np.clip(v, -1, 1) + 1) / 2 * 3                 # FLAIR in P95 units, as in the metrics

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42})
cols = ["T1 (input)", "FLAIR (real)", "Med-DDPM", "Ours", "|Error| Med-DDPM", "|Error| Ours"]
fig, axes = plt.subplots(len(cases), 6, figsize=(7.16, 1.42 * len(cases) + 0.25), squeeze=False,
                         gridspec_kw=dict(wspace=0.03, hspace=0.06))
for r, (c, tag) in enumerate(cases):
    src, tgt, m, w = L("src", c), L("tgt", c), L("mask", c) > 0, L("wmh", c) == 1
    po, pm = P(p_ours, c), P(p_med, c)
    k = int(w.sum((0, 1)).argmax()) if w.any() else src.shape[2] // 2
    xs, ys = np.where(m[:, :, k])
    box = (slice(max(xs.min() - 3, 0), xs.max() + 4), slice(max(ys.min() - 3, 0), ys.max() + 4), k)
    sl = lambda v: np.rot90(v[box])
    imgs = [(sl(src), "gray", -1, 1), (sl(to_u(tgt)), "gray", 0, 1.6), (sl(to_u(pm)), "gray", 0, 1.6),
            (sl(to_u(po)), "gray", 0, 1.6),
            (sl(np.where(m, np.abs(to_u(pm) - to_u(tgt)), 0)), "inferno", 0, 0.8),
            (sl(np.where(m, np.abs(to_u(po) - to_u(tgt)), 0)), "inferno", 0, 0.8)]
    for j, (im, cm, lo, hi) in enumerate(imgs):
        ax = axes[r, j]
        h = ax.imshow(im, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)
        if r == 0:
            ax.set_title(cols[j], fontsize=8, pad=3)
        if j in (2, 3):
            row = med.loc[c] if j == 2 else o.loc[c]
            ax.text(0.97, 0.03, f"{row.psnr:.2f} dB", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=7, color="w", bbox=dict(fc="k", ec="none", alpha=0.55, pad=1.2))
        if j in (1, 2, 3) and w[:, :, k].any():
            ax.contour(np.rot90(w[box]).astype(float), levels=[0.5], colors="#56B4E9", linewidths=0.45) if j == 1 else None
    axes[r, 0].set_ylabel(tag, fontsize=8)
cax = fig.add_axes([0.905, 0.12, 0.008, 0.72 if len(cases) > 1 else 0.6])
cb = fig.colorbar(h, cax=cax)
cb.set_label("|Error| (P95 units)", fontsize=7)
cb.ax.tick_params(labelsize=7, width=0.4, length=2)
cb.outline.set_linewidth(0.4)
fig.subplots_adjust(left=0.03, right=0.9, top=0.9, bottom=0.03)
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
print("cases", cases, "saved", out)
