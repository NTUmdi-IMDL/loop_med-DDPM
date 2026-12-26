"""Training on BraTS (T1W -> T1CE) with wmh.train() of this repository, unchanged; ablations by option:
  --place none        no looped transformer
  --loops 1           block applied once
  --aux-weight 0      no auxiliary loss
  --no-wave           no Haar transform
Only the validation probe is replaced: it computes the denoising loss that selects best.pt and skips the diagnostics of wmh.py.
A run that has a last.pt is resumed. Output: <out>/<name>/<run>/{best,ema,last}.pt
Usage: python brats/train.py --name base_s42 --data data/data_brats --out runs/brats --seed 42"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import wmh  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--name", required=True); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
p.add_argument("--place", default="dec8"); p.add_argument("--loops", type=int, default=4)
p.add_argument("--aux-weight", type=float, default=0.1); p.add_argument("--no-wave", action="store_true")
p.add_argument("--steps", type=int, default=200000); p.add_argument("--stop-at", type=int, default=None)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--probe-every", type=int, default=2500); p.add_argument("--log-every", type=int, default=200)


@torch.no_grad()
def probe(model, cases, size, device):
    """Denoising L1 loss (EMA weights, fixed noise) on the validation cases at the timesteps of wmh.py."""
    model.eval()
    amp, _ = wmh.precision(device)
    out = np.zeros(len(wmh.FRACS)); g = torch.Generator().manual_seed(1234)
    for c in cases:
        full = c["src"].shape
        s = [min(u, v) for u, v in zip(size, full)]
        o = [(v - u) // 32 * 16 for u, v in zip(s, full)]
        src, tgt = wmh.crop(c, s, o)
        noise = torch.randn(src.shape, generator=g)
        for i, f in enumerate(wmh.FRACS):
            t = torch.tensor([int(f * wmh.T)], device=device)
            with amp:
                out[i] += wmh.denoise_loss(model, src.to(device), tgt.to(device), t, noise.to(device), o)[0].item()
    model.train()
    if not np.isfinite(out).all():
        raise SystemExit("validation loss is not finite")
    return {"loss": out / len(cases)}


if __name__ == "__main__":
    x = p.parse_args()
    a = argparse.Namespace(
        command="train", place=x.place, loops=1 if x.place == "none" else x.loops, step_aware=x.place != "none", deep=128,
        wave=not x.no_wave, pred="x0", aux_weight=x.aux_weight, patch="96,240,240", steps=x.steps, stop_at=x.stop_at, lr=1e-4,
        lr_end=1e-5, probe_every=x.probe_every, log_every=x.log_every, checkpoint=False, ddim="5", ddpm="1,5,25", split="val",
        weights="ema", seed=x.seed, data=x.data, out=str(Path(x.out) / x.name))
    wmh.probe = probe
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    d = wmh.run_dir(a); d.mkdir(parents=True, exist_ok=True)
    json.dump(dict(options=vars(x), wmh_args=vars(a), torch=torch.__version__, gpu=torch.cuda.get_device_name()),
              open(d / f"config_{int(time.time())}.json", "w"), indent=1)
    wmh.train(a, torch.device("cuda"))
    print("TRAIN_DONE", x.name, flush=True)
