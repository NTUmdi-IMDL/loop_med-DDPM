"""EMBC 2027 paper: test-set evaluation, figure data and efficiency benchmark (WMH 2017, T1W -> FLAIR).

This script only imports wmh.py / loopddpm; it does not change them.

  python tools/paper_eval.py            # everything, results in runs/paper/
  python tools/paper_eval.py --quick    # 2 test cases, for checking that it runs

Image metrics (same definitions as https://github.com/NTUmdi-IMDL/W4/blob/main/evaluation/wmh_image.py): on the preprocessing grid,
FLAIR in P95 units x = (v + 1) / 2 * 3, inside the head mask: MAE, PSNR = 10 log10(9 / MSE),
SSIM = 3D SSIM (Gaussian window sigma 1.5, truncate 3.5, population covariance, data range 3, outside-mask
voxels set to 0) averaged over the mask, lesion MAE over WMH voxels (label 1).
Sampling follows the validation protocol of wmh.py: DDPM (eta = 1) from t = 225, per-case noise seed 1000 + n.
"""
import argparse
import csv
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import wmh  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

RUNS = ROOT / "runs" / "v2"
OURS = {42: "wave_deep128_dec8_R4_x0_aware", 43: "wave_deep128_dec8_R4_x0_aware_s43",
        44: "wave_deep128_dec8_R4_x0_aware_s44"}
NOLOOP = {42: "wave_deep128_none_x0", 43: "wave_deep128_none_x0_s43", 44: "wave_deep128_none_x0_s44"}


# ------------------------------------------------------------------ metrics
def ssim_map(a, b, data_range=3.0, sigma=1.5, truncate=3.5):
    """Same arithmetic as skimage.metrics.structural_similarity(a, b, gaussian_weights=True, sigma=1.5,
    use_sample_covariance=False, data_range=3.0, full=True)[1]."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    f = lambda v: gaussian_filter(v, sigma=sigma, truncate=truncate, mode="reflect")
    ua, ub = f(a), f(b)
    vaa, vbb, vab = f(a * a) - ua * ua, f(b * b) - ub * ub, f(a * b) - ua * ub
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    return ((2 * ua * ub + c1) * (2 * vab + c2)) / ((ua ** 2 + ub ** 2 + c1) * (vaa + vbb + c2))


def metrics(pred, root, split, case):
    """pred: numpy array on the preprocessing grid, nibabel axis order (x, y, z)."""
    L = lambda k: np.load(f"{root}/prep/{split}/{k}/{case}.npy")
    y = (L("tgt").astype(np.float32) + 1) / 2 * 3
    m, w = L("mask") > 0, L("wmh") == 1
    x = (np.clip(pred.astype(np.float32), -1, 1) + 1) / 2 * 3
    d = np.abs(x - y)
    mse = float(((x - y) ** 2)[m].mean())
    s = ssim_map(np.where(m, y, 0), np.where(m, x, 0))
    return {"mae": float(d[m].mean()), "psnr": float(10 * np.log10(9.0 / mse)), "ssim": float(s[m].mean()),
            "lesion_mae": float(d[w].mean()) if w.any() else float("nan"), "lesion_vox": int(w.sum())}


def to_xyz(pred_zxy, case):
    """Undo wmh.load_split: drop the padding and go back from (z, x, y) to (x, y, z)."""
    sx, sy, sz = case["shape"]
    return pred_zxy[:sz, :sx, :sy].float().cpu().numpy().transpose(1, 2, 0)


# ------------------------------------------------------------------ models
def load_ours(folder, device, place="dec8", loops=4, aware=True):
    ck = torch.load(RUNS / folder / "best.pt", map_location="cpu", weights_only=True)
    model = wmh.make_model(place, loops, device, deep=128, wave=True, pred="x0", step_aware=aware)
    model.load_state_dict(ck["ema"])
    return model.eval()


def load_meddpm(device):
    """Released Med-DDPM (wmh_MedDDPM.pt), loaded exactly as wmh.released() does."""
    model = wmh.make_model("none", 1, device)
    state = torch.load(wmh.weight("wmh_MedDDPM.pt"), map_location="cpu", weights_only=True)["ema"]
    own = model.state_dict()
    for k, v in state.items():
        k = k.replace("denoise_fn.", "denoise_fn.unet.", 1)
        assert k in own and own[k].shape == v.shape, k
        own[k] = v
    model.load_state_dict(own)
    return model.eval()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def run_test(model, cases, steps, root, split, device, tag, writer, save_dir=None):
    rows = []
    for n, c in enumerate(cases):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        sync(device)
        tic = time.perf_counter()
        p = wmh.sample(model, c["src"][None, None].float(), c["mask"][None, None], steps, 1000 + n, device, 1.0)[0, 0]
        sync(device)
        sec = time.perf_counter() - tic
        mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else float("nan")
        pred = to_xyz(p, c)
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            np.save(save_dir / f"{c['case']}.npy", pred.astype(np.float16))
        r = {**tag, "steps": steps, "case": c["case"], "seconds": sec, "peak_GiB": mem,
             **metrics(pred, root, split, c["case"])}
        writer.writerow(r)
        rows.append(r)
    keys = ("psnr", "mae", "ssim", "lesion_mae", "seconds")
    avg = {k: np.nanmean([r[k] for r in rows]) for k in keys}
    print(f"{tag} | {steps:3d} steps | " + " | ".join(f"{k} {avg[k]:.4f}" for k in keys), flush=True)
    return rows


# ------------------------------------------------------------------ figure data
@torch.no_grad()
def capture(model, case, device, out):
    """Same quantities as the architecture figure needs (x_t and x0-prediction at each of the 5 steps)."""
    src, mask = case["src"][None, None].float().to(device), case["mask"][None, None].to(device)
    amp, _ = wmh.precision(device)
    keep = {"src": src[0, 0], "tgt": case["tgt"].float(), "mask": case["mask"], "wmh": case["wmh"]}
    iso = wmh.iso_start(src, mask, device)
    keep["iso"] = iso[0, 0]
    g = torch.Generator().manual_seed(1005)
    t = torch.full((1,), wmh.T_START, device=device, dtype=torch.long)
    x = model.q_sample(iso, t, torch.randn(src.shape, generator=g).to(device))
    seq = torch.linspace(wmh.T_START, 0, 5).round().long().tolist()
    torch.manual_seed(1005)
    for n, i in enumerate(seq):
        keep[f"x{n}"] = x[0, 0].clone()
        with amp:
            out_ = model.denoise_fn(torch.cat([x, src], 1), torch.full((1,), i, device=device, dtype=torch.long))
        x0 = wmh.to_x0(model, x, torch.full((1,), i, device=device, dtype=torch.long), out_.float()).clamp(-1, 1)
        keep[f"p{n}"] = x0[0, 0]
        if n == len(seq) - 1:
            break
        a, b = model.alphas_cumprod[i], model.alphas_cumprod[seq[n + 1]]
        var = (1 - b) / (1 - a) * (1 - a / b)
        x = (b.sqrt() * x0 + (1 - b - var).clamp_min(0).sqrt() * (x - a.sqrt() * x0) / (1 - a).sqrt()
             + var.sqrt() * torch.randn_like(x))
    keep["haar"] = model.denoise_fn.haar(src)[0]
    np.savez_compressed(out, **{k: (v.float().cpu().numpy().astype(np.float16) if v.is_floating_point()
                                    else v.cpu().numpy()) for k, v in keep.items()})


# ------------------------------------------------------------------ efficiency
def cwdm_net(device):
    """cWDM UNet as trained for the comparison (official repo third_party/cwdm, commit 1e4a1e5, unchanged):
    num_channels 32, channel_mult 1,2,2,4,4, 2 res blocks, no attention, 3D, 32 -> 8 channels.
    pywt is only used by wavelet layers that this configuration never builds, so a stub module is enough."""
    sys.modules.setdefault("pywt", types.ModuleType("pywt"))
    sys.path.insert(0, str(ROOT / "third_party" / "cwdm"))
    from guided_diffusion.unet import UNetModel
    net = UNetModel(image_size=224, in_channels=32, model_channels=32, out_channels=8, num_res_blocks=2,
                    attention_resolutions=(), dropout=0, channel_mult=(1, 2, 2, 4, 4), num_classes=None,
                    use_checkpoint=False, use_fp16=False, num_heads=1, num_head_channels=-1, num_heads_upsample=-1,
                    use_scale_shift_norm=False, resblock_updown=True, use_new_attention_order=False, dims=3,
                    num_groups=32, bottleneck_attention=False, additive_skips=False, resample_2d=False)
    net.to(device)                                     # cWDM overrides .to() and returns None
    return net.eval()


@torch.no_grad()
def bench(device, shape, repeat, out):
    """One network evaluation per model, same GPU, mixed precision as in wmh.py. 1 MAC = 2 FLOPs."""
    amp, _ = wmh.precision(device)
    z, x, y = shape
    jobs = [("Med-DDPM", lambda: wmh.make_model("none", 1, device).denoise_fn, (1, 2, z, x, y), 226),
            ("cWDM (20.4M)", lambda: cwdm_net(device), (1, 32, 112, 112, 80), 1000),
            ("Ours", lambda: load_ours(OURS[42], device).denoise_fn, (1, 2, z, x, y), 5)]
    rows = []
    for name, build, size, nfe in jobs:
        try:
            net = build()
        except Exception as e:                         # report, do not stop the whole run
            print(f"bench {name}: could not build ({e})", flush=True)
            continue
        inp, t = torch.randn(*size, device=device), torch.full((1,), 100, device=device, dtype=torch.long)
        with amp, FlopCounterMode(display=False) as counter:
            net(inp, t)
        gflops = counter.get_total_flops() / 1e9
        params = sum(p.numel() for n, p in net.named_parameters() if "aux_head" not in n) / 1e6
        for _ in range(3):
            with amp:
                net(inp, t)
        sync(device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(repeat):
            tic = time.perf_counter()
            with amp:
                net(inp, t)
            sync(device)
            times.append(time.perf_counter() - tic)
        sec = float(np.median(times))
        mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else float("nan")
        r = {"model": name, "input": "x".join(map(str, size[1:])), "params_M": round(params, 2), "NFE": nfe,
             "GFLOPs_per_NFE": round(gflops, 1), "TFLOPs_per_volume": round(gflops * nfe / 1000, 1),
             "sec_per_NFE": round(sec, 4), "sec_per_volume": round(sec * nfe, 2), "peak_GiB": round(mem, 2),
             "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
        rows.append(r)
        print("bench", r, flush=True)
        del net, inp
        if device.type == "cuda":
            torch.cuda.empty_cache()
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "data" / "data_flair"))
    p.add_argument("--out", default=str(ROOT / "runs" / "paper"))
    p.add_argument("--quick", action="store_true", help="2 test cases only, to check the script")
    p.add_argument("--skip-meddpm-all", action="store_true", help="do not run Med-DDPM (226 steps) on every test case")
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print("device", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "", flush=True)

    cases = wmh.load_split(a.data, "test")
    if a.quick:
        cases = cases[:2]
    print(f"{len(cases)} test cases", flush=True)

    # 1) our model, 3 seeds; step sweep 1/5/10/25; predictions of seed 42 (5 steps) are kept for figures
    f = open(out / "test_scores.csv", "a", newline="", encoding="utf-8")
    fields = ["model", "seed", "steps", "case", "seconds", "peak_GiB", "mae", "psnr", "ssim", "lesion_mae", "lesion_vox"]
    writer = csv.DictWriter(f, fields)
    if f.tell() == 0:
        writer.writeheader()
    done = set()
    for r in csv.DictReader(open(out / "test_scores.csv", encoding="utf-8")):
        done.add((r["model"], r["seed"], r["steps"]))
    plan = [("ours", s, OURS[s], st) for s in (42, 43, 44) for st in (5, 1, 10, 25)]
    plan += [("noloop", s, NOLOOP[s], 5) for s in (42, 43, 44)]
    for name, seed, folder, steps in plan:
        if (name, str(seed), str(steps)) in done:
            continue
        model = load_ours(folder, device, *(("dec8", 4, True) if name == "ours" else ("none", 1, False)))
        keep = out / "pred_ours_s42" if (name == "ours" and seed == 42 and steps == 5) else None
        run_test(model, cases, steps, a.data, "test", device, {"model": name, "seed": seed}, writer, keep)
        f.flush()
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None

    # 2) architecture-figure data (same validation case as the earlier figure) and efficiency
    val = {c["case"]: c for c in wmh.load_split(a.data, "val")}
    capture(load_ours(OURS[42], device), val.get("U_31", next(iter(val.values()))), device, out / "cap_ours_U31.npz")
    shape = tuple(int(16 * round(np.median([c["src"].shape[i] for c in cases]) / 16)) for i in range(3))
    bench(device, shape, 5 if a.quick else 20, out / "bench.csv")

    # 3) Med-DDPM (released, 226 DDPM steps from t = 225) on the test set, same protocol, predictions kept
    if not a.skip_meddpm_all and not ("meddpm", "42", "226") in done:
        run_test(load_meddpm(device), cases, wmh.T_START + 1, a.data, "test", device, {"model": "meddpm", "seed": 42},
                 writer, out / "pred_meddpm")
    f.close()
    json.dump({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "cases": len(cases)}, open(out / "DONE.json", "w"))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
