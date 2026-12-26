"""Animated demo for the README: sagittal, coronal and axial slices swept through one test case
(input T1, real target, our prediction, absolute error).
Usage: python paper/make_demo_gifs.py <data_root> <pred_dir> <case> <out_dir> [prefix]
WMH (default prefix t1w2flair): <pred_dir>/<case>.npy written by tools/paper_eval.py (e.g. runs/paper/pred_ours_s42).
BraTS (prefix t1w2t1ce): <pred_dir>/<case>.npy written by brats/eval.py --save."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
from matplotlib import cm

root, pred_dir, case, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
prefix = sys.argv[5] if len(sys.argv) > 5 else "t1w2flair"
out.mkdir(parents=True, exist_ok=True)
D = root / "prep" / "test"
L = lambda k: np.load(D / k / f"{case}.npy").astype(np.float32)
src, tgt, m = L("src"), L("tgt"), L("mask") > 0
pred = np.load(pred_dir / f"{case}.npy").astype(np.float32)
BRATS = prefix.startswith("t1w2t1ce")
SCALE, TOP, ETOP = (1, 1.0, 0.5) if BRATS else (3, 1.3, 0.8)   # intensity range of the evaluation; upper display limits
u = lambda v: (np.clip(v, -1, 1) + 1) / 2 * SCALE      # WMH: FLAIR in P95 units; BraTS: [0, 1]
ZS = 1.0 if BRATS else 3.0                             # slice spacing (mm); in-plane is 1 mm
if BRATS:                                              # BraTS stores y from anterior to posterior
    src, tgt, m, pred = (v[:, ::-1] for v in (src, tgt, m, pred))
H, N, PANEL = 168, 150, 170                            # gif height, frames, panel width

vols = {"input": ((src + 1) / 2, "gray", 0, 1), "real": (u(tgt) * m, "gray", 0, TOP),
        "ours": (u(pred) * m, "gray", 0, TOP), "error": (np.abs(u(pred) - u(tgt)) * m, "inferno", 0, ETOP)}
xs, ys, zs = (np.where(m.any(axis=tuple(j for j in range(3) if j != i)))[0] for i in range(3))
rng = [np.linspace(a.min(), a.max(), N).round().astype(int) for a in (xs, ys, zs)]


def tile(img, cmap, lo, hi, aspect):
    """img: 2D slice (rows top->bottom); aspect = mm per row / mm per column."""
    rgb = (getattr(cm, cmap)(np.clip((img - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)
    h, w = img.shape[0] * aspect, img.shape[1]
    s = min(PANEL / w, H / h)
    im = Image.fromarray(rgb).resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
    canvas = Image.new("RGB", (PANEL, H))
    canvas.paste(im, ((PANEL - im.width) // 2, (H - im.height) // 2))
    return canvas


for name, (v, cmap, lo, hi) in vols.items():
    frames = []
    for f in range(N):
        i, j, k = rng[0][f], rng[1][f], rng[2][f]
        sag = np.flipud(v[i, :, :].T)                  # rows: z (superior at top), cols: y
        cor = np.flipud(v[:, j, :].T)                  # rows: z, cols: x
        axi = np.flipud(v[:, :, k].T)                  # rows: y (anterior at top), cols: x
        g = Image.new("RGB", (3 * PANEL + 2, H))
        for p, (sl, asp) in enumerate(((sag, ZS), (cor, ZS), (axi, 1.0))):
            g.paste(tile(sl, cmap, lo, hi, asp), (p * (PANEL + 1), 0))
        frames.append(g.convert("P", palette=Image.ADAPTIVE, colors=128))
    frames[0].save(out / f"{prefix}_{name}.gif", save_all=True, append_images=frames[1:], duration=30, loop=0)
    print("saved", out / f"{prefix}_{name}.gif")
