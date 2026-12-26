"""Scores one checkpoint on BraTS with the sampler of the paper: pure noise at t = 249, five steps (--steps changes the number),
eta = 1, noise seed 1000 + case index.
Metrics inside the brain mask with intensities mapped to [0, 1]: MAE, PSNR (data range 1), 3D SSIM (Gaussian, sigma 1.5), and the
MAE over the enhancing tumour (et_mae).
Usage: python brats/eval.py <checkpoint> <out.csv> <data root> <val|test> [--steps 5] [--limit N] [--only CASE ...] [--save DIR]
--save writes each prediction to DIR/<case>.npy (x, y, z), intensities in [-1, 1]."""
import argparse, csv, os, sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load(root, split, kind, case):
    return np.load(f"{root}/prep/{split}/{kind}/{case}.npy")


def ssim_map(a, b, data_range=1.0):
    from scipy.ndimage import gaussian_filter
    a, b = a.astype(np.float64), b.astype(np.float64)
    f = lambda v: gaussian_filter(v, sigma=1.5, truncate=3.5, mode="reflect")
    ua, ub = f(a), f(b)
    vaa, vbb, vab = f(a * a) - ua * ua, f(b * b) - ub * ub, f(a * b) - ua * ub
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    return ((2 * ua * ub + c1) * (2 * vab + c2)) / ((ua ** 2 + ub ** 2 + c1) * (vaa + vbb + c2))


def score(job):
    root, split, case, pred = job
    unit = lambda v: (np.clip(v.astype(np.float32), -1, 1) + 1) / 2
    x, y = unit(pred), unit(load(root, split, "tgt", case))
    m, e = load(root, split, "mask", case) > 0, load(root, split, "wmh", case) == 1
    d, s = np.abs(x - y), ssim_map(np.where(m, y, 0), np.where(m, x, 0))
    return dict(case=case, mae=float(d[m].mean()), psnr=float(-10 * np.log10(float(((x - y) ** 2)[m].mean()))),
                ssim=float(s[m].mean()), et_mae=float(d[e].mean()) if e.any() else float("nan"), et_vox=int(e.sum()))


def generate(ckpt, root, split, limit, steps=5, only=None):
    import torch
    sys.path.insert(0, str(ROOT))
    import wmh
    wmh.T_START = 249
    wmh.iso_start = lambda src, mask, device: torch.zeros_like(src, device=device)
    c = torch.load(ckpt, map_location="cpu", weights_only=True)
    a, d = argparse.Namespace(**c["args"]), torch.device("cuda")
    model = wmh.make_model(a.place, a.loops, d, deep=a.deep, wave=a.wave, pred=a.pred, step_aware=a.step_aware)
    model.load_state_dict(c["ema"]); model.eval()
    for i, case in enumerate(sorted(f.stem for f in Path(f"{root}/prep/{split}/src").glob("*.npy"))[:limit]):
        if only and case not in only:
            continue                                   # the index i, and with it the noise seed, stays that of the full list
        x = torch.from_numpy(load(root, split, "src", case).transpose(2, 0, 1).copy()).float()[None, None]
        with torch.no_grad():
            y = wmh.sample(model, x, torch.ones_like(x, dtype=torch.uint8), steps, 1000 + i, d, 1.0)[0, 0]
        yield root, split, case, y.float().cpu().numpy().transpose(1, 2, 0).astype(np.float16)


def saved(jobs, folder):
    for j in jobs:
        if folder:
            os.makedirs(folder, exist_ok=True)
            np.save(f"{folder}/{j[2]}.npy", j[3])
        yield j


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpt"); p.add_argument("out"); p.add_argument("root"); p.add_argument("split", choices=["val", "test"])
    p.add_argument("--steps", type=int, default=5); p.add_argument("--limit", type=int); p.add_argument("--only", nargs="+")
    p.add_argument("--save")
    a = p.parse_args(); out, split = a.out, a.split
    with get_context("spawn").Pool(8) as pool:
        rows = list(pool.imap(score, saved(generate(a.ckpt, a.root, split, a.limit, a.steps, a.only), a.save)))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + ".part", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    os.replace(out + ".part", out)
    print("EVAL_DONE", split, len(rows),
          {k: round(float(np.nanmean([r[k] for r in rows])), 4) for k in ("psnr", "mae", "ssim", "et_mae")}, flush=True)
