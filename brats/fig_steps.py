"""PSNR, SSIM and enhancing-tumour MAE versus the number of sampling steps, from the CSV files of brats/eval.py --steps K.
Usage: python brats/fig_steps.py <out.png> 1=<csv> 2=<csv> 3=<csv> 5=<csv> ..."""
import csv, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out, files = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
K = sorted(map(int, files))
rows = {k: list(csv.DictReader(open(files[str(k)]))) for k in K}
mean = lambda k, m: float(np.nanmean([float(r[m] or "nan") for r in rows[k]]))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 9})
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2))
for ax, (m, label) in zip(axes, (("psnr", "PSNR (dB) ↑"), ("ssim", "SSIM ↑"), ("et_mae", "Tumour MAE ↓"))):
    y = [mean(k, m) for k in K]
    ax.plot(range(len(K)), y, color="#2a78d6", lw=1.6, marker="o", ms=4.5)
    if 5 in K:
        i = K.index(5); ax.plot(i, y[i], "o", ms=9, mfc="none", mec="#333333", mew=1)
    ax.set_xticks(range(len(K)), K); ax.set_xlabel("Sampling steps"); ax.set_title(label, fontsize=9)
    ax.margins(y=0.15); ax.grid(axis="y", color="#e4e4e0", lw=0.5); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    print(m, dict(zip(K, np.round(y, 4))))
fig.tight_layout(pad=0.4); fig.savefig(out, dpi=300)
