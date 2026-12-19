"""Downstream WMH segmentation of synthetic FLAIR (nnU-Net, official WMH 2017 metrics).

1. Real FLAIR of the 60 official training cases (train + val) -> nnU-Net training set; test FLAIR on the native grid.
2. Synthetic test FLAIR (ours, Med-DDPM) pasted back to the native FLAIR grid.
3. nnU-Net v2, 3d_fullres, fold "all", nnUNetTrainer_250epochs, trained on real FLAIR only.
4. The same network segments real and synthetic test FLAIR; scored against the official labels.

Run from the repository root:  python tools/downstream/run_downstream.py --nnunet_py <python with nnunetv2>
Each stage writes a .done marker, so a rerun resumes.
"""
import argparse, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PREDS = {"ours": "runs/paper/pred_ours_s42", "meddpm": "runs/paper/pred_meddpm"}
TR = "nnUNetTrainer_250epochs"


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def stage(name, out, cmd, env):
    mark = out / f"{name}.done"
    if mark.exists():
        log(f"skip {name}")
        return
    log(f"start {name}: {' '.join(map(str, cmd))}")
    t = time.time()
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT, env=env)
    if r.returncode != 0:
        log(f"FAILED {name} (exit {r.returncode})")
        sys.exit(r.returncode)
    mark.write_text(f"{time.time() - t:.0f} s\n")
    log(f"done {name} in {time.time() - t:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nnunet_py", required=True, help="python.exe of an environment with nnunetv2")
    ap.add_argument("--data_root", default="data/data_flair")
    ap.add_argument("--out", default="runs/downstream")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--preds", default="", help="extra name=folder pairs, comma separated")
    a = ap.parse_args()
    out = (ROOT / a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    for kv in filter(None, a.preds.split(",")):
        k, v = kv.split("=", 1); PREDS[k] = v
    nn = out / "nnunet"
    env = os.environ.copy()
    env.update(nnUNet_raw=str(nn / "raw"), nnUNet_preprocessed=str(nn / "preprocessed"),
               nnUNet_results=str(nn / "results"), nnUNet_compile="false", PYTHONUNBUFFERED="1", PYTHONUTF8="1",
               nnUNet_n_proc_DA="2", OMP_NUM_THREADS="4")
    D = nn / "raw" / "Dataset601_WMHFLAIR"; D.mkdir(parents=True, exist_ok=True)
    py = a.nnunet_py
    scr = Path(py).parent
    exe = lambda n: scr / (n + (".exe" if os.name == "nt" else ""))

    stage("01_real", out, [py, HERE / "wmh_to_native.py", "real", "--root", a.data_root, "--out", D,
                           "--workers", a.workers], env)
    for k, p in PREDS.items():
        stage(f"02_pred_{k}", out, [py, HERE / "wmh_to_native.py", "pred", "--root", a.data_root, "--out", D,
                                    "--pred_dir", p, "--name", k, "--split", "test", "--workers", a.workers], env)
    stage("03_plan", out, [py, HERE / "plan_nnunet.py", "--np", a.workers], env)
    stage("04_train", out, [exe("nnUNetv2_train"), "601", "3d_fullres", "all", "-tr", TR], env)
    for k in ["real"] + list(PREDS):
        stage(f"05_predict_{k}", out, [exe("nnUNetv2_predict"), "-i", D / f"imagesTs_{k}", "-o", out / "seg" / k,
                                       "-d", "601", "-c", "3d_fullres", "-f", "all", "-tr", TR, "-npp", "1", "-nps", "1"], env)
        stage(f"06_score_{k}", out, [py, HERE / "wmh_lesion.py", "--data", "data/WMH", "--seg_dir", out / "seg" / k,
                                     "--out", out / f"wmh_seg_{k}.csv", "--workers", a.workers], env)
    (out / "DONE.txt").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    log("ALL DONE")
