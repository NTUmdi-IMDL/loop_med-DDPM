"""WMH downstream segmentation: write nnU-Net inputs on the NATIVE FLAIR grid.

real : FLAIR / P95 (the translation target's scale) times the T1-derived head mask. Train + val (all 60 official
       training cases) -> imagesTr / labelsTr (WMH label 1; label 2 "other pathology" -> 0); test -> imagesTs_real.
pred : a prediction (crop grid, [-1, 1]) -> (v + 1) / 2 * 3 (P95 units; no statistic of the real FLAIR is used)
       -> pasted into the 1 mm resampled grid (0 outside the crop) -> trilinear back to the native shape
       -> times the native head mask -> images{Ts,Val}_<name>.
Reads <root>/prep/<split>/{mask,meta}; meta["src"] is the official case folder (pre/FLAIR.nii.gz, wmh.nii.gz).

Usage:
  python evaluation/wmh_to_native.py real --root /path/to/data_flair --out $nnUNet_raw/Dataset601_WMHFLAIR
  python evaluation/wmh_to_native.py pred --root /path/to/data_flair --out $nnUNet_raw/Dataset601_WMHFLAIR \
      --pred_dir runs/paper/pred_ours_s42 --name ours --split test
"""
import argparse, json, os, sys
from multiprocessing import Pool
import numpy as np, nibabel as nib, torch, torch.nn.functional as Fn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import cases, load_pred, meta

def rs(a, shape, order):
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
    return Fn.interpolate(t, size=tuple(shape), mode="trilinear" if order else "nearest",
                          align_corners=False if order else None)[0, 0].numpy()


def native_mask(root, mt, split, c):
    m = np.zeros(mt["res_shape"], np.float32)
    lo, hi = mt["crop_lo"], mt["crop_hi"]
    m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = np.load(f"{root}/prep/{split}/mask/{c}.npy")
    return rs(m, mt["native_shape"], 0) > 0.5


def save(a, mt, path, dtype=np.float32):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nib.save(nib.Nifti1Image(a.astype(dtype), np.array(mt["native_affine"])), path)


def real(args):
    root, out, c, split = args
    mt = meta(root, split, c)
    F = np.asanyarray(nib.load(mt["src"] + "/pre/FLAIR.nii.gz").dataobj).astype(np.float32)
    x = np.maximum(F, 0) / mt["flair_p95"] * native_mask(root, mt, split, c)
    if split == "test":
        save(x, mt, f"{out}/imagesTs_real/{c}_0000.nii.gz")
    else:
        save(x, mt, f"{out}/imagesTr/{c}_0000.nii.gz")
        w = np.asanyarray(nib.load(mt["src"] + "/wmh.nii.gz").dataobj)
        save((w == 1).astype(np.uint8), mt, f"{out}/labelsTr/{c}.nii.gz", np.uint8)
    return c


def pred(args):
    root, out, pred_dir, name, split, c = args
    mt = meta(root, split, c)
    lo, hi = mt["crop_lo"], mt["crop_hi"]
    v = (np.clip(load_pred(pred_dir, c, [h - l for l, h in zip(lo, hi)]), -1, 1) + 1) / 2 * 3
    g = np.zeros(mt["res_shape"], np.float32)
    g[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = v
    x = rs(g, mt["native_shape"], 1) * native_mask(root, mt, split, c)
    save(x, mt, f"{out}/images{'Ts' if split == 'test' else 'Val'}_{name}/{c}_0000.nii.gz")
    return c


def _map(fn, jobs, workers):
    """Plain loop for workers <= 1 (no child processes, which each load the libraries again)."""
    if workers <= 1:
        return [fn(j) for j in jobs]
    with Pool(workers) as p:
        return p.map(fn, jobs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["real", "pred"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True, help="nnU-Net raw dataset folder, e.g. $nnUNet_raw/Dataset601_WMHFLAIR")
    ap.add_argument("--pred_dir"); ap.add_argument("--name"); ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=8)
    A = ap.parse_args()
    if A.mode == "real":
        jobs = [(A.root, A.out, c, sp) for sp in ("train", "val", "test") for c in cases(A.root, sp)]
        n = len(_map(real, jobs, A.workers))
        ntr = sum(j[3] != "test" for j in jobs)
        json.dump({"channel_names": {"0": "FLAIR"}, "labels": {"background": 0, "WMH": 1}, "numTraining": ntr,
                   "file_ending": ".nii.gz", "overwrite_image_reader_writer": "NibabelIOWithReorient"},
                  open(f"{A.out}/dataset.json", "w"), indent=1)
        print("written", n, "cases;", ntr, "for training")
    else:
        assert A.pred_dir and A.name, "pred mode needs --pred_dir and --name"
        n = len(_map(pred, [(A.root, A.out, A.pred_dir, A.name, A.split, c) for c in cases(A.root, A.split)], A.workers))
        print("written", n, "cases ->", f"{A.out}/images{'Ts' if A.split == 'test' else 'Val'}_{A.name}")
