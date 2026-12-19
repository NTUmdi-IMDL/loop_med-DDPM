"""WMH lesion segmentation metrics (official MICCAI WMH 2017 challenge metrics).

Re-implemented line by line from the challenge's evaluation.py (https://wmh.isi.uu.nl/): label 2 (other pathology)
is removed from the result; Dice (1 - scipy dice distance); HD95 (outer boundary by 2D erosion (1, 1, 0), world
coordinates, KD-tree, maximum of the two 95th percentiles; NaN when nothing is segmented); AVD (%); lesion recall and
lesion F1 (fully connected components).

Usage:
  python evaluation/wmh_lesion.py --data /path/to/WMH --seg_dir /path/to/nnunet_pred/ours --out results/wmh_seg_ours.csv
--data is the official data folder; the truth of each test case is <data>/<official_folder>/wmh.nii.gz
(official_folder from prep/wmh2017.csv). --seg_dir holds <case>.nii.gz on the native FLAIR grid.
"""
import argparse, os
from multiprocessing import Pool
import numpy as np, pandas as pd, SimpleITK as sitk, scipy.spatial


def getImages(testFilename, resultFilename):
    testImage = sitk.ReadImage(testFilename)
    resultImage = sitk.ReadImage(resultFilename)
    assert testImage.GetSize() == resultImage.GetSize()
    resultImage.CopyInformation(testImage)
    maskedTestImage = sitk.BinaryThreshold(testImage, 0.5, 1.5, 1, 0)
    nonWMHImage = sitk.BinaryThreshold(testImage, 1.5, 2.5, 0, 1)
    maskedResultImage = sitk.Mask(resultImage, nonWMHImage)
    if "integer" in maskedResultImage.GetPixelIDTypeAsString():
        bResultImage = sitk.BinaryThreshold(maskedResultImage, 1, 1000, 1, 0)
    else:
        bResultImage = sitk.BinaryThreshold(maskedResultImage, 0.5, 1000, 1, 0)
    return maskedTestImage, bResultImage


def getDSC(t, r):
    return 1.0 - scipy.spatial.distance.dice(sitk.GetArrayFromImage(t).flatten(), sitk.GetArrayFromImage(r).flatten())


def getHausdorff(t, r):
    s = sitk.StatisticsImageFilter(); s.Execute(r)
    if s.GetSum() == 0:
        return float("nan")
    hT = sitk.GetArrayFromImage(sitk.Subtract(t, sitk.BinaryErode(t, (1, 1, 0))))
    hR = sitk.GetArrayFromImage(sitk.Subtract(r, sitk.BinaryErode(r, (1, 1, 0))))
    tc = [t.TransformIndexToPhysicalPoint(x.tolist()) for x in np.transpose(np.flipud(np.nonzero(hT)))]
    rc = [t.TransformIndexToPhysicalPoint(x.tolist()) for x in np.transpose(np.flipud(np.nonzero(hR)))]
    d = lambda a, b: scipy.spatial.KDTree(a, leafsize=100).query(b, k=1, eps=0, p=2)[0]
    return max(np.percentile(d(tc, rc), 95), np.percentile(d(rc, tc), 95))


def getLesionDetection(t, r):
    cc = sitk.ConnectedComponentImageFilter(); cc.SetFullyConnected(True)
    ccT = cc.Execute(t); lR = sitk.Multiply(ccT, sitk.Cast(r, sitk.sitkUInt32))
    nW = len(np.unique(sitk.GetArrayFromImage(ccT))) - 1
    recall = 1.0 if nW == 0 else float(len(np.unique(sitk.GetArrayFromImage(lR))) - 1) / nW
    ccR = cc.Execute(r); lT = sitk.Multiply(ccR, sitk.Cast(t, sitk.sitkUInt32))
    nD = len(np.unique(sitk.GetArrayFromImage(ccR))) - 1
    precision = 1.0 if nD == 0 else float(len(np.unique(sitk.GetArrayFromImage(lT))) - 1) / nD
    f1 = 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)
    return recall, f1


def getAVD(t, r):
    a, b = sitk.StatisticsImageFilter(), sitk.StatisticsImageFilter(); a.Execute(t); b.Execute(r)
    return float(abs(a.GetSum() - b.GetSum())) / float(a.GetSum()) * 100


def one(row):
    c, truth, seg = row
    t, r = getImages(truth, seg)
    rec, f1 = getLesionDetection(t, r)
    return {"case": c, "dice": getDSC(t, r), "hd95": getHausdorff(t, r), "avd": getAVD(t, r), "recall": rec, "f1": f1}


def _map(fn, jobs, workers):
    """Plain loop for workers <= 1 (no child processes, which each load the libraries again)."""
    if workers <= 1:
        return [fn(j) for j in jobs]
    with Pool(workers) as p:
        return p.map(fn, jobs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="official WMH data folder")
    ap.add_argument("--seg_dir", required=True)
    ap.add_argument("--splits", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "prep", "wmh2017.csv"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    df = pd.read_csv(a.splits); df = df[df.split == a.split]
    def truth(f):
        """The official archive names this scanner 'Philips_VU .PETMR_01.'; the unpacked folder may be 'Philips_VU_PETMR_01'."""
        p = f"{a.data}/{f}/wmh.nii.gz"
        return p if os.path.exists(p) else p.replace("Philips_VU .PETMR_01.", "Philips_VU_PETMR_01")
    jobs = [(c, truth(f), f"{a.seg_dir}/{c}.nii.gz") for c, f in zip(df.case, df.official_folder)]
    missing = [j[1] for j in jobs if not os.path.exists(j[1])]
    assert not missing, missing[:3]
    o = pd.DataFrame(_map(one, jobs, a.workers))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    o.to_csv(a.out, index=False)
    print(f"n={len(o)}", o[["dice", "hd95", "avd", "recall", "f1"]].mean().round(4).to_dict(),
          "HD95 NaN:", int(o.hd95.isna().sum()), "->", a.out)
