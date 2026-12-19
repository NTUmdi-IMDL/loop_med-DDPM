"""Test-set evaluation of ablation runs with the paper protocol (5 steps from pure noise at t* = 249, or with --iso from the intensity-mapped start at 225,
per-case noise seed 1000 + n), plus parameters, GFLOPs per evaluation at 48 x 176 x 224 and network time.

  python tools/eval_runs.py --tag haar  --dir runs/v3_haar --place dec8 --loops 4 --nowave
  python tools/eval_runs.py --tag r1    --dir runs/v2      --place dec8 --loops 1
  python tools/eval_runs.py --tag aux0  --dir runs/v2_aux0 --place dec8 --loops 4
  python tools/eval_runs.py --tag meddpm_steps --meddpm --steps 5,25
Writes runs/paper/abl_<tag>.csv and runs/paper/abl_<tag>_bench.csv.
"""
import argparse, csv, sys, time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import wmh  # noqa: E402
import paper_eval as pe  # noqa: E402


@torch.no_grad()
def bench(model, device, shape=(48, 176, 224)):
    amp, _ = wmh.precision(device)
    x = torch.randn(1, 2, *shape, device=device)
    t = torch.full((1,), 112, device=device, dtype=torch.long)
    with FlopCounterMode(display=False) as fc:
        with amp:
            model.denoise_fn(x, t)
    times = []
    for _ in range(23):
        pe.sync(device); tic = time.perf_counter()
        with amp:
            model.denoise_fn(x, t)
        pe.sync(device); times.append(time.perf_counter() - tic)
    times = sorted(times[3:])
    return {"params_M": sum(p.numel() for p in model.parameters()) / 1e6, "gflops_nfe": fc.get_total_flops() / 1e9,
            "sec_nfe": times[len(times) // 2]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dir", default="runs/v2")
    ap.add_argument("--place", default="dec8")
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--nowave", action="store_true")
    ap.add_argument("--meddpm", action="store_true", help="released Med-DDPM instead of trained runs")
    ap.add_argument("--steps", default="5")
    ap.add_argument("--iso", action="store_true", help="intensity-mapped start at t* = 225 instead of pure noise at 249")
    a = ap.parse_args()
    if not a.iso:                                       # start chosen on the validation scans
        wmh.T_START = 249
        wmh.iso_start = lambda src, mask, device: torch.zeros_like(src, device=device)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = str(ROOT / "data" / "data_flair")
    cases = wmh.load_split(root, "test")
    steps = [int(s) for s in a.steps.split(",")]
    out = ROOT / "runs" / "paper"
    if a.meddpm:
        models = {42: ("meddpm", lambda: pe.load_meddpm(device))}
    else:
        name = a.place if a.place == "none" else f"{a.place}_R{a.loops}"
        name = f"deep128_{name}" if a.nowave else f"wave_deep128_{name}"
        name = f"{name}_x0" + ("" if a.place == "none" else "_aware")
        models = {}
        for seed in (42, 43, 44):
            folder = ROOT / a.dir / (name if seed == 42 else f"{name}_s{seed}")

            def load(folder=folder):
                ck = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
                m = wmh.make_model(a.place, a.loops, device, deep=128, wave=not a.nowave, pred="x0",
                                   step_aware=a.place != "none")
                m.load_state_dict(ck["ema"])
                return m.eval()
            if (folder / "best.pt").exists():
                models[seed] = (str(folder.relative_to(ROOT)), load)
            else:
                print("missing", folder, flush=True)
    brows = []
    with open(out / f"abl_{a.tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "run", "steps", "case", "seconds", "peak_GiB",
                                          "mae", "psnr", "ssim", "lesion_mae", "lesion_vox"])
        w.writeheader()
        for seed, (run, load) in models.items():
            model = load()
            brows.append({"seed": seed, "run": run, **bench(model, device)})
            print("bench", brows[-1], flush=True)
            for k in steps:
                pe.run_test(model, cases, k, root, "test", device, {"seed": seed, "run": run}, w)
            del model
            torch.cuda.empty_cache()
    with open(out / f"abl_{a.tag}_bench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "run", "params_M", "gflops_nfe", "sec_nfe"])
        w.writeheader(); w.writerows(brows)
    print(f"eval_runs {a.tag} done", flush=True)


if __name__ == "__main__":
    main()
