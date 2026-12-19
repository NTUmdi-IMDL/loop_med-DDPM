"""MICCAI WMH 2017 (T1w -> FLAIR): preprocessing into the standard layout of w4lib/data.py (src = T1, tgt = FLAIR,
mask = head mask, wmh = lesion labels for evaluation).
Source: <WMH>/{training,test}/<site>[/<scanner>]/<id>/pre/{T1,FLAIR}.nii.gz (T1 already registered to FLAIR) + wmh.nii.gz (0 bg, 1 WMH, 2 other).
- Resample in-plane to 1 mm (z kept, 3 mm), trilinear (torch, align_corners=False); labels nearest. Native grid kept in meta for back-resampling.
- Head mask from T1 ONLY (no target information at test time): T1 > 0.1*P95(T1>0), largest component, holes filled slice-wise and in 3D.
- Crop: mask bbox + 4 voxel margin.  T1: per-case P0.5-P99.5 inside mask -> [-1,1].  FLAIR: v / P95(inside mask), clip [0,3] -> [-1,1]
  (training lesions reach at most 2.24 x P95, so lesions are not clipped; the SynthRAD P99.5 clip would cut ~46% of lesion voxels). Outside mask -> -1.
- Split: training 60 -> 54 train + 6 val (2 per site, seed 42); official test 110 untouched (split = test).
Usage: python prep/wmh.py <WMH dir (training/, test/)> <data_root>

Copied from W4 (github.com/NTUmdi-MIDL/W4, GPL-3.0). Changes: Windows paths, 4 worker processes, and the split is read
from W4's published wmh2017.csv instead of being drawn again."""
import sys, os, glob, json, numpy as np, nibabel as nib, pandas as pd, torch, torch.nn.functional as Fn
from scipy import ndimage as nd
from multiprocessing import Pool
SRC, OUT = sys.argv[1].replace("\\", "/"), sys.argv[2]; MARGIN = 4

def cid(path):
    p = path.replace("\\", "/")[len(SRC):].strip("/").split("/"); i = p.index("training") if "training" in p else p.index("test")
    rest = p[i + 1:]
    site = {"Utrecht": "U", "Singapore": "S", "Amsterdam": "A"}[rest[0]]
    scan = "" if len(rest) == 2 else "_" + {"GE3T": "GE3T", "GE1T5": "GE1T5"}.get(rest[1], "PHIL")
    return f"{site}{scan}_{rest[-1]}", rest[0] + ("" if len(rest) == 2 else "/" + rest[1])

def resample(a, shape, order):
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
    t = Fn.interpolate(t, size=shape, mode="trilinear" if order else "nearest", align_corners=False if order else None)
    return t[0, 0].numpy()

def head_mask(t):
    m = t > 0.1 * np.percentile(t[t > 0], 95)
    lab, n = nd.label(m); m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    for z in range(m.shape[2]): m[:, :, z] = nd.binary_fill_holes(m[:, :, z])
    return nd.binary_fill_holes(m)

def prep(args):
    path, case, sp = args
    F = nib.load(f"{path}/pre/FLAIR.nii.gz"); T = nib.load(f"{path}/pre/T1.nii.gz"); W = nib.load(f"{path}/wmh.nii.gz")
    assert F.shape == T.shape == W.shape and abs(F.affine - T.affine).max() < 1e-2 and abs(F.affine - W.affine).max() < 1e-2, case
    zo = np.array(F.header.get_zooms()[:3], float); tgt = np.array([1.0, 1.0, zo[2]])
    shp = tuple(int(round(s * z / t)) for s, z, t in zip(F.shape, zo, tgt))
    f = resample(np.asanyarray(F.dataobj), shp, 1); t = resample(np.asanyarray(T.dataobj), shp, 1)
    w = resample(np.asanyarray(W.dataobj), shp, 0).astype(np.uint8)
    f = np.maximum(f, 0); t = np.maximum(t, 0); m = head_mask(t)
    i = np.argwhere(m); lo = np.maximum(i.min(0) - MARGIN, 0); hi = np.minimum(i.max(0) + 1 + MARGIN, m.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi)); f, t, w, m = f[sl], t[sl], w[sl], m[sl]
    p0, p1 = np.percentile(t[m], [0.5, 99.5]); tn = np.clip((t - p0) / max(p1 - p0, 1e-6), 0, 1) * 2 - 1
    s = np.percentile(f[m], 95); fn = np.clip(f / s, 0, 3) / 3 * 2 - 1
    tn[~m] = -1; fn[~m] = -1
    od = f"{OUT}/prep/{sp}"
    for k, a in (("src", tn.astype(np.float16)), ("tgt", fn.astype(np.float16)), ("mask", m.astype(np.uint8)), ("wmh", w)):
        os.makedirs(f"{od}/{k}", exist_ok=True); np.save(f"{od}/{k}/{case}.npy", a)
    les = w == 1
    meta = {"case": case, "split": sp, "src": path, "native_shape": list(F.shape), "native_affine": F.affine.tolist(), "native_zooms": zo.tolist(),
            "res_shape": list(shp), "res_affine": (F.affine @ np.diag([*(tgt / zo), 1])).tolist(), "crop_lo": lo.tolist(), "crop_hi": hi.tolist(),
            "t1_p005": float(p0), "t1_p995": float(p1), "flair_p95": float(s)}
    os.makedirs(f"{od}/meta", exist_ok=True); json.dump(meta, open(f"{od}/meta/{case}.json", "w"))
    return {"case": case, "split": sp, "cx": int(hi[0] - lo[0]), "cy": int(hi[1] - lo[1]), "cz": int(hi[2] - lo[2]),
            "mask_frac_res": float(m.mean()), "lesion_vox": int(les.sum()), "lesion_clipped": float((f[les] / s > 3).mean()) if les.any() else 0.0,
            "lesion_in_mask": float(m[les].mean()) if les.any() else 1.0, "flair_signal_outside_mask": float((f[~m] > 0.1 * s).mean())}

if __name__ == "__main__":
    rows = []
    for sp_src in ("training", "test"):
        for p in sorted(glob.glob(f"{SRC}/{sp_src}/*/[0-9]*") + glob.glob(f"{SRC}/{sp_src}/Amsterdam/*/[0-9]*")):
            c, center = cid(p); rows.append({"case": c, "center": center, "path": p, "src_split": sp_src})
    df = pd.DataFrame(rows); assert df.case.is_unique and (df.src_split == "training").sum() == 60 and (df.src_split == "test").sum() == 110
    official = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wmh2017.csv")).set_index("case").split
    assert set(df.case) == set(official.index), "cases differ from W4's split file"
    df["split"] = df.case.map(official)
    os.makedirs(f"{OUT}/splits", exist_ok=True); os.makedirs(f"{OUT}/stats", exist_ok=True)
    df[["case", "center", "split", "path"]].to_csv(f"{OUT}/splits/split.csv", index=False)
    print(pd.crosstab(df.center, df.split))
    with Pool(4) as pool: st = pd.DataFrame(pool.map(prep, list(zip(df.path, df.case, df.split))))
    st.to_csv(f"{OUT}/stats/prep_stats.csv", index=False)
    print(st.groupby("split")[["cx", "cy", "cz"]].agg(["min", "max"]))
    print("FLAIR>0.1*P95 outside mask: max frac", st.flair_signal_outside_mask.max().round(4)); print("lesion clipped max", st.lesion_clipped.max(), " lesion inside mask min", st.lesion_in_mask.min(), " mask frac", st.mask_frac_res.min().round(3), st.mask_frac_res.max().round(3))
    print("PREP_DONE", len(st))
