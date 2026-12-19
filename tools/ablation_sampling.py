"""Sampling ablations for the paper (no retraining).

val : start step t* in {100, 150, 200, 225, 249}, 5 steps, intensity-mapped start (choice of t*).
test: start from pure noise at t = 249 (no intensity mapping), 5 and 25 steps.
All three seeds of the model with the loop; metrics and noise seeds as in tools/paper_eval.py.
Writes runs/paper/ablation_sampling.csv (one row per case) and resumes if it exists.

  python tools/ablation_sampling.py
"""
import csv, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import wmh  # noqa: E402
import paper_eval as pe  # noqa: E402

OUT = ROOT / "runs" / "paper" / "ablation_sampling.csv"
ISO = wmh.iso_start
NOISE = lambda src, mask, device: torch.zeros_like(src, device=device)   # x_t* = sqrt(a) * 0 + sqrt(1-a) * eps


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = str(ROOT / "data" / "data_flair")
    jobs = [("val", "iso", ts, 5) for ts in (100, 150, 200, 225, 249)]
    jobs += [("test", "noise", 249, 5), ("test", "noise", 249, 25)]
    done = set()
    if OUT.exists():
        for r in csv.DictReader(open(OUT)):
            done.add((r["split"], r["start"], int(r["t_start"]), int(r["steps"]), int(r["seed"]), r["case"]))
    fields = ["split", "start", "t_start", "steps", "seed", "case", "seconds", "peak_GiB",
              "mae", "psnr", "ssim", "lesion_mae", "lesion_vox"]
    new = not OUT.exists()
    f = open(OUT, "a", newline=""); w = csv.DictWriter(f, fieldnames=fields)
    if new:
        w.writeheader()
    data = {s: wmh.load_split(root, s) for s in ("val", "test")}
    for seed, folder in pe.OURS.items():
        model = pe.load_ours(folder, device)
        for split, start, ts, steps in jobs:
            cases = data[split]
            todo = [(n, c) for n, c in enumerate(cases) if (split, start, ts, steps, seed, c["case"]) not in done]
            if not todo:
                continue
            wmh.T_START = ts
            wmh.iso_start = ISO if start == "iso" else NOISE
            rows = []
            for n, c in todo:
                p = wmh.sample(model, c["src"][None, None].float(), c["mask"][None, None], steps, 1000 + n, device, 1.0)[0, 0]
                r = {"split": split, "start": start, "t_start": ts, "steps": steps, "seed": seed, "case": c["case"],
                     "seconds": "", "peak_GiB": "", **pe.metrics(pe.to_xyz(p, c), root, split, c["case"])}
                w.writerow(r); f.flush(); rows.append(r)
            m = lambda k: sum(r[k] for r in rows) / len(rows)
            print(f"seed {seed} {split} {start} t*={ts} K={steps}: PSNR {m('psnr'):.3f} SSIM {m('ssim'):.4f} "
                  f"MAE {m('mae'):.4f} lesion {m('lesion_mae'):.4f}", flush=True)
        del model
        torch.cuda.empty_cache()
    wmh.T_START, wmh.iso_start = 225, ISO
    print("ablation_sampling done", flush=True)


if __name__ == "__main__":
    main()
