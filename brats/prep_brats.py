"""BraTS 2023 GLI training set (1251 cases) -> prep/{t1n,t1c,t2w,t2f,mask,seg}/<case>.npy, meta/<case>.json, splits/brats_seed42.csv.
- Fixed crop for every case (no per-case crop): nibabel (x, y, z) 240x240x155 -> x[31:223], y[8:232], z padded 155 -> 160
  (2 slices before, 3 after). Chosen from the union-of-modalities brain extent of all 1251 cases (x 37-215, y 10-228, z 0-154);
  192x224x160 is the smallest multiple-of-32 box that holds every case.
- Brain mask = union of non-zero voxels of the four modalities.
- Intensity: per case and modality, divide by the 99.5th percentile of that modality inside the brain mask,
  clip to [0, 1], map to [-1, 1]; background (outside the mask and the z padding) = -1.
- Split by patient (BraTS-GLI-<patient>-<timepoint>; 1133 patients, 118 with two time points), seed 42: shuffled patients fill
  test until >= 126 cases, then val until >= 125, the rest train (~1000).
Outputs (OUT): prep/{t1n,t1c,t2w,t2f}/<case>.npy float16 (192, 224, 160); prep/mask/<case>.npy uint8; prep/seg/<case>.npy uint8;
meta/<case>.json (p99.5 per modality); splits/brats_seed42.csv (case, patient, split).
Usage: python prep_brats.py SRC_DIR OUT_DIR [NPROC]"""
import csv, json, os, random, sys
from multiprocessing import Pool
import numpy as np, nibabel as nib

SRC, OUT = sys.argv[1], sys.argv[2]; NP = int(sys.argv[3]) if len(sys.argv) > 3 else 16
MODS = ["t1n", "t1c", "t2w", "t2f"]
X, Y, ZPAD = slice(31, 223), slice(8, 232), (2, 3)
SHAPE = (192, 224, 160)


def crop(v, fill):
    v = v[X, Y, :]
    return np.pad(v, ((0, 0), (0, 0), ZPAD), constant_values=fill)


def one(c):
    if os.path.exists(f"{OUT}/meta/{c}.json"):
        return c, "skip"
    vols = {m: np.asanyarray(nib.load(f"{SRC}/{c}/{c}-{m}.nii.gz").dataobj).astype(np.float32) for m in MODS}
    assert all(v.shape == (240, 240, 155) for v in vols.values()), c
    mask = np.zeros((240, 240, 155), bool)
    for v in vols.values():
        mask |= v != 0
    # the crop must not cut brain voxels
    assert not mask[:31].any() and not mask[223:].any() and not mask[:, :8].any() and not mask[:, 232:].any(), (c, "brain outside crop")
    meta = {"case": c, "crop": "x[31:223] y[8:232] z pad (2,3)", "p995": {}}
    for m, v in vols.items():
        p = float(np.percentile(v[mask], 99.5)); assert p > 0, (c, m, p)
        meta["p995"][m] = p
        u = np.where(mask, np.clip(v / p, 0, 1) * 2 - 1, -1.0)
        u = crop(u, -1.0).astype(np.float16); assert u.shape == SHAPE
        os.makedirs(f"{OUT}/prep/{m}", exist_ok=True); np.save(f"{OUT}/prep/{m}/{c}.npy", u)
    os.makedirs(f"{OUT}/prep/mask", exist_ok=True); np.save(f"{OUT}/prep/mask/{c}.npy", crop(mask, 0).astype(np.uint8))
    seg = np.asanyarray(nib.load(f"{SRC}/{c}/{c}-seg.nii.gz").dataobj).astype(np.uint8)
    os.makedirs(f"{OUT}/prep/seg", exist_ok=True); np.save(f"{OUT}/prep/seg/{c}.npy", crop(seg, 0))
    os.makedirs(f"{OUT}/meta", exist_ok=True); json.dump(meta, open(f"{OUT}/meta/{c}.json", "w"))
    return c, "ok"


if __name__ == "__main__":
    cases = sorted(d for d in os.listdir(SRC) if d.startswith("BraTS-GLI-"))
    assert len(cases) == 1251, len(cases)
    os.makedirs(f"{OUT}/splits", exist_ok=True)
    pat = {}
    for c in cases:
        pat.setdefault(c.split("-")[2], []).append(c)
    P = sorted(pat); random.Random(42).shuffle(P)
    split, n = {}, {"test": 0, "val": 0}
    for p in P:
        s = "test" if n["test"] < 126 else ("val" if n["val"] < 125 else "train")
        for c in pat[p]:
            split[c] = s
        if s in n:
            n[s] += len(pat[p])
    with open(f"{OUT}/splits/brats_seed42.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["case", "patient", "split"])
        for c in cases:
            w.writerow([c, c.split("-")[2], split[c]])
    cnt = {s: sum(v == s for v in split.values()) for s in ("train", "val", "test")}
    print("SPLIT", cnt, "patients", len(P), flush=True)
    with Pool(NP) as pool:
        for k, (c, st) in enumerate(pool.imap_unordered(one, cases), 1):
            if k % 100 == 0:
                print(k, c, st, flush=True)
    print("PREP_DONE", len(cases), flush=True)
