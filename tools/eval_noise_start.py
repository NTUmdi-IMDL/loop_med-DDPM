"""Test-set evaluation with the start chosen on the validation scans: pure Gaussian noise at t* = 249
(the last step of the schedule), DDPM-style updates (eta = 1), per-case noise seed 1000 + n.

  ours    : seeds 42-44, 1 / 5 / 10 / 25 steps; seed 42 at 5 steps saved to runs/paper/pred_ours_noise_s42/
  noloop  : seeds 42-44, 5 steps
  meddpm  : released Med-DDPM, 5 / 25 steps
Also scores the validation scans at 1 / 5 / 10 / 25 steps (runs/paper/val_scores_noise.csv) and saves the five sampling states of validation case U_31 (runs/paper/cap_ours_noise_U31.npz) for Fig. 1.
Writes runs/paper/test_scores_noise.csv (same columns as test_scores.csv) and resumes if it exists.
"""
import csv, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import wmh  # noqa: E402
import paper_eval as pe  # noqa: E402

OUT = ROOT / "runs" / "paper" / "test_scores_noise.csv"
FIELDS = ["model", "seed", "steps", "case", "seconds", "peak_GiB", "mae", "psnr", "ssim", "lesion_mae", "lesion_vox"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = str(ROOT / "data" / "data_flair")
    cases = wmh.load_split(root, "test")
    wmh.T_START = 249
    wmh.iso_start = lambda src, mask, device: torch.zeros_like(src, device=device)
    done = set()
    if OUT.exists():
        for r in csv.DictReader(open(OUT)):
            done.add((r["model"], int(r["seed"]), int(r["steps"])))
    new = not OUT.exists()
    f = open(OUT, "a", newline=""); w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    jobs = [("ours", s, k, lambda fo=fo: pe.load_ours(fo, device)) for s, fo in pe.OURS.items() for k in (5, 1, 10, 25)]
    jobs += [("noloop", s, 5, lambda fo=fo: pe.load_ours(fo, device, place="none", loops=1, aware=False))
             for s, fo in pe.NOLOOP.items()]
    jobs += [("meddpm", 42, k, lambda: pe.load_meddpm(device)) for k in (5, 25)]
    cache = {}
    for model_name, seed, k, load in jobs:
        if (model_name, seed, k) in done:
            continue
        key = (model_name, seed)
        if key not in cache:
            cache.clear(); torch.cuda.empty_cache()
            cache[key] = load()
        save = ROOT / "runs" / "paper" / "pred_ours_noise_s42" if (model_name, seed, k) == ("ours", 42, 5) else None
        rows = pe.run_test(cache[key], cases, k, root, "test", device, {"model": model_name, "seed": seed}, w, save)
        f.flush()
    vout = ROOT / "runs" / "paper" / "val_scores_noise.csv"      # choice of the number of steps, validation scans
    if not vout.exists():
        vcases = wmh.load_split(root, "val")
        with open(vout, "w", newline="") as vf:
            vw = csv.DictWriter(vf, fieldnames=FIELDS); vw.writeheader()
            for s_, fo in pe.OURS.items():
                m = pe.load_ours(fo, device)
                for k in (1, 5, 10, 25):
                    pe.run_test(m, vcases, k, root, "val", device, {"model": "ours", "seed": s_}, vw)
                del m; torch.cuda.empty_cache()
    cap = ROOT / "runs" / "paper" / "cap_ours_noise_U31.npz"     # architecture-figure data, same case as before
    if not cap.exists():
        val = {c["case"]: c for c in wmh.load_split(root, "val")}
        pe.capture(pe.load_ours(pe.OURS[42], device), val.get("U_31", next(iter(val.values()))), device, cap)
    print("eval_noise_start done", flush=True)


if __name__ == "__main__":
    main()
