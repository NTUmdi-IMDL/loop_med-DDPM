"""Fig. 2 of the EMBC paper: two WMH test cases, T1 input, real FLAIR, Med-DDPM, ours and their error maps.
Case choice (fixed before looking at the images): the case whose PSNR (ours, seed 42, 5 steps) is closest to the
median, and the case with the most lesion voxels. Axial slice with the most lesion voxels, cropped to the head mask.
Usage: python paper/fig2_qualitative.py <data_root> <paper_eval out dir> <out.pdf>
Needs <out dir>/test_scores.csv, pred_ours_s42/ and pred_meddpm/ written by tools/paper_eval.py."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, res, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
D = root / "prep" / "test"
L = lambda k, c: np.load(D / k / f"{c}.npy")
ld = lambda d, c: np.load(res / d / f"{c}.npy").astype(np.float32)
u = lambda v: (np.clip(v, -1, 1) + 1) / 2 * 3                  # FLAIR in P95 units, as in the evaluation
psnr = lambda p, t, m: 10 * np.log10(9 / np.mean((u(p)[m] - u(t)[m]) ** 2))

s = pd.read_csv(res / "test_scores.csv")
o = s[(s.model == "ours") & (s.seed == 42) & (s.steps == 5)].set_index("case")
cases = [((o.psnr - o.psnr.median()).abs().idxmin(), "Median case"), (o.lesion_vox.idxmax(), "Largest lesion load")]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42})
cols = ["T1 (input)", "FLAIR (real)", "Med-DDPM", "Ours", "|Error| Med-DDPM", "|Error| Ours"]
fig, axes = plt.subplots(2, 6, figsize=(7.16, 2.95), gridspec_kw=dict(wspace=0.03, hspace=0.05))
for r, (c, tag) in enumerate(cases):
    src, tgt, m, w = L("src", c), L("tgt", c), L("mask", c) > 0, L("wmh", c) == 1
    po, pm = ld("pred_ours_s42", c), ld("pred_meddpm", c)
    k = int(w.sum((0, 1)).argmax())
    xs, ys = np.where(m[:, :, k])
    box = (slice(max(xs.min() - 3, 0), xs.max() + 4), slice(max(ys.min() - 3, 0), ys.max() + 4), k)
    sl = lambda v: np.rot90(v[box])
    err = lambda p: sl(np.where(m, np.abs(u(p) - u(tgt)), 0))
    ims = [(sl(src), "gray", -1, 1), (sl(u(tgt)), "gray", 0, 1.6), (sl(u(pm)), "gray", 0, 1.6),
           (sl(u(po)), "gray", 0, 1.6), (err(pm), "inferno", 0, .8), (err(po), "inferno", 0, .8)]
    for j, (im, cm, lo, hi) in enumerate(ims):
        ax = axes[r, j]
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)
        h = ax.imshow(im, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        if cm == "inferno":
            hc = h
        if r == 0:
            ax.set_title(cols[j], fontsize=8, pad=3)
        if j == 1:
            ax.contour(np.rot90(w[box]).astype(float), levels=[.5], colors="#56B4E9", linewidths=.5)
        if j in (2, 3):
            ax.text(.97, .03, f"{psnr(pm if j == 2 else po, tgt, m):.2f} dB", transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=7, color="w", bbox=dict(fc="k", ec="none", alpha=.6, pad=1.2))
    axes[r, 0].set_ylabel(tag, fontsize=8)
cax = fig.add_axes([0.912, 0.14, 0.008, 0.70])
cb = fig.colorbar(hc, cax=cax)
cb.ax.tick_params(labelsize=7)
cb.set_label("|Error| (P95 units)", fontsize=7)
fig.savefig(out, bbox_inches="tight")
print("saved", out)
