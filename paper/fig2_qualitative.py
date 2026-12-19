"""Fig. 2: qualitative comparison on two WMH test cases (median PSNR of our model, and the largest lesion load).
Usage: python fig2_qualitative.py <data_root> <pred_ours_dir> <pred_meddpm_dir> <scores.csv> <out.pdf> [<pred_cwdm_dir> <pred_asyndiff_dir>]
With the two baseline folders, all four models are shown, with the error maps of cWDM (best baseline) and ours."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

root, p_ours, p_med, scores, out = map(Path, sys.argv[1:6])
extra = [Path(p) for p in sys.argv[6:8]]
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


def psnr(pred, c):
    m, y = L("mask", c) > 0, to_u(L("tgt", c).astype(np.float32))
    return float(10 * np.log10(9.0 / ((to_u(pred) - y) ** 2)[m].mean()))

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42})
if extra:
    cols = ["T1 (input)", "FLAIR (real)", "Med-DDPM", "cWDM", "AsynDiff", "Ours", "|Error| cWDM", "|Error| Ours"]
    dirs = {"Med-DDPM": p_med, "cWDM": extra[0], "AsynDiff": extra[1], "Ours": p_ours}
else:
    cols = ["T1 (input)", "FLAIR (real)", "Med-DDPM", "Ours", "|Error| Med-DDPM", "|Error| Ours"]
    dirs = {"Med-DDPM": p_med, "Ours": p_ours}
n = len(cols)
fig, axes = plt.subplots(len(cases), n, figsize=(7.16, (7.16 / n) * 1.12 * len(cases) + 0.25), squeeze=False,
                         gridspec_kw=dict(wspace=0.03, hspace=0.06))
for r, (c, tag) in enumerate(cases):
    src, tgt, m, w = L("src", c), L("tgt", c), L("mask", c) > 0, L("wmh", c) == 1
    preds = {k: P(d, c) for k, d in dirs.items()}
    k = int(w.sum((0, 1)).argmax()) if w.any() else src.shape[2] // 2
    xs, ys = np.where(m[:, :, k])
    box = (slice(max(xs.min() - 3, 0), xs.max() + 4), slice(max(ys.min() - 3, 0), ys.max() + 4), k)
    sl = lambda v: np.rot90(v[box])
    err = lambda p: sl(np.where(m, np.abs(to_u(p) - to_u(tgt)), 0))
    imgs = [(sl(src), "gray", -1, 1, None), (sl(to_u(tgt)), "gray", 0, 1.6, None)]
    imgs += [(sl(to_u(p)), "gray", 0, 1.6, name) for name, p in preds.items()]
    ref = "cWDM" if extra else "Med-DDPM"
    imgs += [(err(preds[ref]), "inferno", 0, 0.8, None), (err(preds["Ours"]), "inferno", 0, 0.8, None)]
    for j, (im, cm, lo, hi, name) in enumerate(imgs):
        ax = axes[r, j]
        h = ax.imshow(im, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)
        if r == 0:
            ax.set_title(cols[j], fontsize=7 if extra else 8, pad=3)
        if name is not None:
            ax.text(0.97, 0.03, f"{psnr(preds[name], c):.2f}", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=6.5, color="w", bbox=dict(fc="k", ec="none", alpha=0.55, pad=1.0))
        if j == 1 and w[:, :, k].any():
            ax.contour(np.rot90(w[box]).astype(float), levels=[0.5], colors="#56B4E9", linewidths=0.45)
    axes[r, 0].set_ylabel(tag, fontsize=8)
cax = fig.add_axes([0.905, 0.12, 0.008, 0.72 if len(cases) > 1 else 0.6])
cb = fig.colorbar(h, cax=cax)
cb.set_label("|Error| (P95 units)", fontsize=7)
cb.ax.tick_params(labelsize=7, width=0.4, length=2)
cb.outline.set_linewidth(0.4)
fig.subplots_adjust(left=0.03, right=0.9, top=0.9, bottom=0.03)
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
print("cases", cases, "saved", out)
