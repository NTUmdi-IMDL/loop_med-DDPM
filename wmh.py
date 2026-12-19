"""
WMH 2017：T1 -> FLAIR，比較 loop 放在哪裡、跑幾圈。

    python wmh.py train --place mid --loops 4        訓練一組設定，結束後自動在驗證集評分
    python wmh.py eval  --place mid --loops 4        只評分
    python wmh.py released                           用 W4 公開的 Med-DDPM 權重，測試減少去噪步數的影響
    python wmh.py w4                                 用 W4 公開的權重，在同一批驗證資料上評分
    python wmh.py summary                            整理所有結果

輕量版（小波域 + 最深層 256 -> 128 通道 + decoder 1/8 加 4 圈 loop）：
    python wmh.py train --wave --pred x0 --deep 128 --place dec8 --loops 4 --steps 50000 --lr-end 1e-5 --patch 96,240,240
    python wmh.py bench                              量參數、運算量、速度與 GPU 記憶體

一律使用驗證集（6 筆）。測試集 110 筆保留到最後，方法定案後才用 --split test 跑一次。
"""
import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

import loopddpm  # noqa: F401  必須最先匯入，才找得到 Med-DDPM
from diffusion_model.trainer import GaussianDiffusion
from diffusion_model.unet import create_model
from loopddpm.loop_net import PLACES, UNET, LoopUNet

HERE = Path(__file__).resolve().parent
T, T_START = 250, 225                                  # 與 W4 的 Med-DDPM 相同：從第 225 步開始去噪
FRACS = (0.1, 0.3, 0.5, 0.7, 0.9)                      # 檢查用的雜訊程度，由少到多
WEIGHT_URL = "https://github.com/NTUmdi-MIDL/W4/releases/download/checkpoints/"
WEIGHTS = {"wmh_MedDDPM.pt": "fb451943eb338ed4f532d63f1426829b", "wmh_W4.pt": "48c35fbf9b4e460bff7bc3fad553c44a"}


# ------------------------------------------------------------------ 資料
def load_split(root, split, keys=("src", "tgt", "mask", "wmh")):
    """回傳每個病例的字典。軸向由 (x, y, z) 轉成 (z, x, y)，尾端補到 16 的倍數，與 W4 相同。"""
    folder = Path(root) / "prep" / split
    cases = []
    for f in sorted((folder / "src").glob("*.npy")):
        item = {"case": f.stem}
        for k in keys:
            a = np.load(folder / k / f.name)
            item["shape"] = a.shape
            v = torch.from_numpy(a.transpose(2, 0, 1).copy())
            pad = [p for n in reversed(v.shape) for p in (0, -n % 16)]
            item[k] = F.pad(v.float(), pad, value=-1.0).half() if k in ("src", "tgt") else F.pad(v, pad)
        cases.append(item)
    if not cases:
        raise SystemExit(f"{folder} 沒有資料，請先執行 bash 3_get_data.sh")
    return cases


def crop(case, size, offset):
    sl = tuple(slice(o, o + s) for o, s in zip(offset, size))
    return case["src"][sl][None, None].float(), case["tgt"][sl][None, None].float()


# ------------------------------------------------------------------ 模型
def make_model(place, loops, device, seed=42, checkpoint=False, deep=256, wave=False, pred="eps", step_aware=False):
    torch.manual_seed(seed)                            # 先建 U-Net 再建 loop，所以各設定的 U-Net 初始權重相同
    net = LoopUNet(place, loops, checkpoint, deep, wave, step_aware)
    model = GaussianDiffusion(net, image_size=192, depth_size=192, timesteps=T, loss_type="l1",
                              with_condition=True, channels=1).to(device)
    model.pred = pred
    return model


def precision(device):
    if device.type == "cpu":
        return torch.autocast("cpu", enabled=False), False
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    return torch.autocast("cuda", dtype=torch.bfloat16 if bf16 else torch.float16), not bf16


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def to_x0(model, x_t, t, out):
    """把網路輸出換算成乾淨影像 x_0。eps：網路預測雜訊；v：Salimans & Ho, 2022；x0：直接預測影像。"""
    a = model.alphas_cumprod[t].view(-1, 1, 1, 1, 1)
    if model.pred == "x0":
        return out
    if model.pred == "v":
        return a.sqrt() * x_t - (1 - a).sqrt() * out
    return model.predict_start_from_noise(x_t, t, out)


def denoise_loss(model, src, tgt, t, noise, origin, aux_weight=0.0):
    x_t = model.q_sample(tgt, t, noise)
    pred = model.denoise_fn(torch.cat([x_t, src], 1), t, origin).float()
    a = model.alphas_cumprod[t].view(-1, 1, 1, 1, 1)
    goal = {"eps": noise, "x0": tgt, "v": a.sqrt() * noise - (1 - a).sqrt() * tgt}[model.pred]
    main = (pred - goal).abs().mean()
    aux = [F.l1_loss(a.float(), F.adaptive_avg_pool3d(tgt, a.shape[2:]))
           for loop in model.denoise_fn.loops.values() for a in loop.aux]
    return main, main + aux_weight * torch.stack(aux).mean() if aux else main


@torch.no_grad()
def probe(model, cases, size, device):
    """在驗證集固定的位置與雜訊上，看關掉 loop 或 bottleneck 會讓去噪 loss 變差多少（%）。"""
    net = model.denoise_fn
    model.eval()
    amp, _ = precision(device)

    same = []

    def measure():
        out = np.zeros(len(FRACS))
        same.clear()
        g = torch.Generator().manual_seed(1234)
        for c in cases:
            full = c["src"].shape
            s = [min(a, b) for a, b in zip(size, full)]
            o = [(b - a) // 32 * 16 for a, b in zip(s, full)]
            src, tgt = crop(c, s, o)
            noise = torch.randn(src.shape, generator=g)
            for i, f in enumerate(FRACS):
                t = torch.tensor([int(f * T)], device=device)
                with amp:
                    out[i] += denoise_loss(model, src.to(device), tgt.to(device), t, noise.to(device), o)[0].item()
                    same.extend([float(v) for v in l.same] for l in net.loops.values() if l.same)
        return out / len(cases)

    base = measure()
    res = {"loss": base}
    if same:
        res["loop_same"] = np.mean(same, 0)            # 每一圈的更新與第 1 圈有多像，1 = 完全相同
    for name, loop in net.loops.items():
        loop.off = True
        res[f"no_{name}"] = (measure() / base - 1) * 100
        loop.off = False
    net.zero_bottleneck = True
    res["no_bottleneck"] = (measure() / base - 1) * 100
    net.zero_bottleneck = False
    model.train()
    return res


# ------------------------------------------------------------------ 取樣與評分
def iso_start(src, mask, device):
    """W4 的起點：用訓練集擬合的對照表，把 T1 亮度換成接近 FLAIR 的亮度。頭部以外設為 -1。"""
    iso = json.loads((HERE / "prep" / "iso_wmh.json").read_text())
    x, y = (torch.tensor(iso[k], device=device, dtype=torch.float32) for k in "xy")
    v = src.clamp(x[0], x[-1]).contiguous()
    k = torch.searchsorted(x, v).clamp(1, len(x) - 1)
    out = (y[k - 1] + (y[k] - y[k - 1]) * (v - x[k - 1]) / (x[k] - x[k - 1] + 1e-12)).clamp(-1, 1)
    return torch.where(mask > 0, out, torch.full_like(out, -1.0))


@torch.no_grad()
def sample(model, src, mask, steps, seed, device, eta=0.0):
    """
    steps 個去噪步驟，平均分布在 225 到 0。eta 決定每一步要不要重新加入雜訊（Song et al., 2021）：
        eta = 0 : DDIM，完全不加，結果只由起點決定
        eta = 1 : DDPM，每步加入少量新雜訊；226 步時就是 W4 使用的原版取樣
    """
    amp, _ = precision(device)
    g = torch.Generator().manual_seed(seed)            # 每個病例的起始雜訊固定，各設定完全相同
    src, mask = src.to(device), mask.to(device)
    t = torch.full((1,), T_START, device=device, dtype=torch.long)
    x = model.q_sample(iso_start(src, mask, device), t, torch.randn(src.shape, generator=g).to(device))

    def x0_from(x, t):
        with amp:
            out = model.denoise_fn(torch.cat([x, src], 1), t)
        return to_x0(model, x, t, out.float()).clamp(-1, 1)

    torch.manual_seed(seed)
    seq = torch.linspace(T_START, 0, steps).round().long().tolist()
    for n, i in enumerate(seq):
        x0 = x0_from(x, torch.full((1,), i, device=device, dtype=torch.long))
        if n == len(seq) - 1:
            return x0
        a, b = model.alphas_cumprod[i], model.alphas_cumprod[seq[n + 1]]
        var = eta ** 2 * (1 - b) / (1 - a) * (1 - a / b)
        x = (b.sqrt() * x0 + (1 - b - var).clamp_min(0).sqrt() * (x - a.sqrt() * x0) / (1 - a).sqrt()
             + (var.sqrt() * torch.randn_like(x) if eta else 0))


def score(pred, case):
    """與 W4 的 evaluation/wmh_image.py 相同：只算頭部遮罩內，數值範圍 0 到 3。"""
    x, y = ((v.float().cpu() + 1) / 2 * 3 for v in (pred, case["tgt"]))
    m, w = case["mask"] > 0, case["wmh"] == 1
    d = (x - y).abs()
    return {"psnr": float(10 * torch.log10(9 / (d[m] ** 2).mean())), "mae": float(d[m].mean()),
            "lesion_mae": float(d[w].mean())}


def evaluate(model, cases, step_list, out, device, tag, eta=0.0, name="val_scores"):
    """name：輸出檔名。val_scores 是 DDIM，val_scores_ddpm 是 DDPM。"""
    model.eval()
    sampler = "DDPM" if eta else "DDIM"
    rows, pics = [], {}
    for s in step_list:
        for n, c in enumerate(cases):
            if device.type == "cuda":
                torch.cuda.synchronize()
            tic = time.perf_counter()
            pred = sample(model, c["src"][None, None].float(), c["mask"][None, None], s, 1000 + n, device, eta)[0, 0]
            if device.type == "cuda":
                torch.cuda.synchronize()
            rows.append({"case": c["case"], "steps": s, "sampler": sampler,
                         "seconds": time.perf_counter() - tic, **score(pred, c)})
            if n == 0:
                pics[f"{sampler} {s} steps"] = pred.float().cpu()
        mine = [r for r in rows if r["steps"] == s]
        avg = {k: np.mean([r[k] for r in mine]) for k in ("psnr", "mae", "lesion_mae", "seconds")}
        print(f"{tag} | {sampler} {s:3d} 步 | PSNR {avg['psnr']:.2f} | MAE {avg['mae']:.4f} "
              f"| 病灶 MAE {avg['lesion_mae']:.4f} | 每筆 {avg['seconds']:.1f} 秒", flush=True)
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    c = cases[0]
    k = int((c["wmh"] == 1).sum((1, 2)).argmax())      # 病灶最多的切片
    panels = [("T1 (input)", c["src"]), ("FLAIR (real)", c["tgt"])] + list(pics.items())
    fig, axes = plt.subplots(1, len(panels), figsize=(2.7 * len(panels), 3.4))
    for ax, (title, v) in zip(axes, panels):
        hi = 1.0 if title.startswith("T1") else 0.2
        ax.imshow(np.rot90(v[k].float().numpy()), cmap="gray", vmin=-1, vmax=hi)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / ("preview.png" if name == "val_scores" else f"preview_{sampler.lower()}.png"), dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ 訓練
def train(a, device):
    out = run_dir(a)
    stop = min(a.stop_at or a.steps, a.steps)          # 學習率曲線仍照 --steps，只是提早停
    out.mkdir(parents=True, exist_ok=True)
    final, ckpt = out / "ema.pt", out / "last.pt"
    if final.exists():
        print(f"{out.name} 已經訓練完，略過")
        return
    size = [int(v) for v in a.patch.split(",")]
    if any(s % 16 for s in size):
        raise SystemExit("--patch 的每個數字都必須是 16 的倍數")
    cases, val = load_split(a.data, "train", ("src", "tgt")), load_split(a.data, "val", ("src", "tgt"))
    model = make_model(a.place, a.loops, device, a.seed, a.checkpoint, a.deep, a.wave, a.pred, a.step_aware)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    amp, use_scaler = precision(device)
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
    start = 0
    if ckpt.exists():
        s = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(s["model"]); ema.load_state_dict(s["ema"])
        opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"])
        start = s["step"]
        print(f"從第 {start} 步接續")
    best = out / "best.pt"                             # 驗證 loss 最低的版本，避免只留下練過頭的最後一版
    best_loss = torch.load(best, map_location="cpu", weights_only=True)["loss"] if best.exists() else math.inf
    n = sum(p.numel() for p in model.parameters())
    print(f"\n=== {out.name}：參數 {n / 1e6:.2f}M，裁切 {size}，共 {stop} 步 ===", flush=True)

    model.train()
    run, count, bad, tic = 0.0, 0, 0, time.perf_counter()
    for step in range(start + 1, stop + 1):
        if a.lr_end:                                   # 餘弦衰減：前面學得快，後面慢慢收斂
            cos = 0.5 * (1 + math.cos(math.pi * step / a.steps))
            for group in opt.param_groups:
                group["lr"] = a.lr_end + (a.lr - a.lr_end) * cos
        # 每一步的病例、裁切位置、雜訊都由步數決定，所以各設定看到的訓練資料完全一樣，接續訓練也不會變
        g = torch.Generator().manual_seed(a.seed * 1_000_003 + step)
        c = cases[int(torch.randint(len(cases), (1,), generator=g))]
        full = c["src"].shape
        sz = [min(s, f) for s, f in zip(size, full)]
        # 起點是 16 的倍數，token 的格線在訓練與推論時才會一致
        o = [int(torch.randint((f - s) // 16 + 1, (1,), generator=g)) * 16 for s, f in zip(sz, full)]
        src, tgt = crop(c, sz, o)
        t = torch.randint(0, T, (1,), generator=g).to(device)
        noise = torch.randn(src.shape, generator=g).to(device)
        with amp:
            main, loss = denoise_loss(model, src.to(device), tgt.to(device), t, noise, o, a.aux_weight)
        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            d = min(0.999, (1 + step) / (10 + step))
            with torch.no_grad():
                for e, p in zip(ema.parameters(), model.parameters()):
                    e.lerp_(p, 1 - d)
            run += main.item(); count += 1
        else:
            bad += 1
            if bad > 20:
                raise SystemExit("loss 多次出現 NaN，請把畫面貼給 Claude")
        if step % a.log_every == 0:
            sec = (time.perf_counter() - tic) / a.log_every
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0
            print(f"{out.name} 步 {step}/{stop} | 去噪 loss {run / max(count, 1):.4f} | 每步 {sec:.2f} 秒 "
                  f"| 記憶體 {mem:.1f} GB | 剩約 {(stop - step) * sec / 3600:.1f} 小時", flush=True)
            run, count, tic = 0.0, 0, time.perf_counter()
        if step % a.probe_every == 0 or step == stop:
            r = probe(ema, val, size, device)
            print(f"[檢查] 步 {step} | 驗證 loss {r['loss'].mean():.4f}" + "".join(
                f" | 關掉 {k[3:]}（雜訊少→多）" + " ".join(f"{v:+.2f}%" for v in r[k]) for k in r if k.startswith("no_"))
                  + (" | 各圈與第1圈相似度 " + " ".join(f"{v:.3f}" for v in r["loop_same"]) if "loop_same" in r else ""), flush=True)
            with open(out / "probe.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, **{k: [float(v) for v in x] for k, x in r.items()}}) + "\n")
            if r["loss"].mean() < best_loss:
                best_loss = float(r["loss"].mean())
                torch.save({"ema": ema.state_dict(), "args": vars(a), "params": n, "step": step, "loss": best_loss}, best)
            tmp = out / "last.tmp"
            torch.save({"step": step, "model": model.state_dict(), "ema": ema.state_dict(),
                        "opt": opt.state_dict(), "scaler": scaler.state_dict()}, tmp)
            tmp.replace(ckpt)
            tic = time.perf_counter()
    torch.save({"ema": ema.state_dict(), "args": vars(a), "params": n}, final)
    ckpt.unlink(missing_ok=True)


def run_dir(a):
    name = a.place if a.place == "none" else f"{a.place}_R{a.loops}"
    name = name if a.deep == 256 else f"deep{a.deep}_{name}"
    name = f"wave_{name}" if a.wave else name
    name = name if a.pred == "eps" else f"{name}_{a.pred}"
    name = f"{name}_aware" if a.step_aware else name
    return Path(a.out) / (name if a.seed == 42 else f"{name}_s{a.seed}")


DDPM_STEPS = [5, 10, 25, 50, T_START + 1]


def run_eval(a, device):
    """每組設定都用 DDIM 與 DDPM 兩種取樣評分，才能分開「步數」與「取樣方法」的影響。"""
    out = run_dir(a)
    target = out if a.weights == "ema" else out.with_name(out.name + "_best")
    target = target if a.split == "val" else target / "test"
    target.mkdir(parents=True, exist_ok=True)
    jobs = [("val_scores", 0.0, [int(s) for s in a.ddim.split(",")]), ("val_scores_ddpm", 1.0, a.ddpm_steps)]
    jobs = [j for j in jobs if not (target / f"{j[0]}.csv").exists()]
    if not jobs:
        print(f"{target.name} 已經評分過，略過")
        return
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()                       # 清掉訓練留下的記憶體，否則評分會變慢，秒數也不準
    model = make_model(a.place, a.loops, device, a.seed, deep=a.deep, wave=a.wave, pred=a.pred, step_aware=a.step_aware)
    model.load_state_dict(torch.load(out / f"{a.weights}.pt", map_location=device, weights_only=True)["ema"])
    cases = load_split(a.data, a.split)
    for name, eta, steps in jobs:
        evaluate(model, cases, steps, target, device, target.name, eta, name)


# ------------------------------------------------------------------ 公開權重
def weight(name):
    """取得 W4 公開的權重，沒有就下載並核對 MD5。"""
    path = HERE / "weights" / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        print(f"下載 W4 公開的權重 {name}...", flush=True)
        part, h = path.with_suffix(".part"), hashlib.md5()
        with urllib.request.urlopen(WEIGHT_URL + name, timeout=120) as r, open(part, "wb") as f:
            while block := r.read(1 << 20):
                f.write(block); h.update(block)
        if h.hexdigest() != WEIGHTS[name]:
            raise SystemExit("權重檔的檢查碼不符，請再執行一次")
        part.replace(path)
    return path


@torch.no_grad()
def w4(a, device):
    """W4：同一個 U-Net，但只輸入 T1、時間固定為 0，一次就輸出 FLAIR。"""
    out = Path(a.out) / "released_W4"
    if (out / "val_scores.csv").exists():
        print("W4 已經評分過，略過")
        return
    out.mkdir(parents=True, exist_ok=True)
    net = create_model(**{**UNET, "in_channels": 1}).to(device).eval()
    net.load_state_dict(torch.load(weight("wmh_W4.pt"), map_location=device, weights_only=True)["ema"])
    amp, _ = precision(device)
    rows = []
    for c in load_split(a.data, "val"):
        if device.type == "cuda":
            torch.cuda.synchronize()
        tic = time.perf_counter()
        with amp:
            p = net(c["src"][None, None].float().to(device), torch.zeros(1, device=device, dtype=torch.long))
        p = p.float().clamp(-1, 1).cpu()[0, 0]
        rows.append({"case": c["case"], "steps": 1, "sampler": "W4", "seconds": time.perf_counter() - tic, **score(p, c)})
    with open(out / "val_scores.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("W4 | PSNR {:.2f} | MAE {:.4f} | 病灶 MAE {:.4f}".format(
        *(np.mean([r[k] for r in rows]) for k in ("psnr", "mae", "lesion_mae"))))


def released(a, device):
    out = Path(a.out) / "released_MedDDPM"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [("val_scores", 0.0, [5, 10, 25, 50]), ("val_scores_ddpm", 1.0, a.ddpm_steps),
            ("val_scores_ddim226", 0.0, [T_START + 1])]
    jobs = [j for j in jobs if not (out / f"{j[0]}.csv").exists()]
    if not jobs:
        print("公開權重已經評分過，略過")
        return
    path = weight("wmh_MedDDPM.pt")
    model = make_model("none", 1, device)
    state = torch.load(path, map_location="cpu", weights_only=True)["ema"]
    own = model.state_dict()
    for k, v in state.items():
        k = k.replace("denoise_fn.", "denoise_fn.unet.", 1)
        if k not in own or own[k].shape != v.shape:
            raise SystemExit(f"權重對不上：{k}")
        own[k] = v
    missing = [k for k in own if k.startswith("denoise_fn.") and k.replace("denoise_fn.unet.", "denoise_fn.", 1) not in state]
    if missing:
        raise SystemExit(f"權重缺少：{missing[:3]}")
    model.load_state_dict(own)
    cases = load_split(a.data, "val")
    for name, eta, steps in jobs:
        evaluate(model, cases, steps, out, device, "公開 Med-DDPM", eta, name)


def gpu_usage(stop, found):
    """背景每 0.2 秒讀一次 nvidia-smi 的 GPU 使用率。"""
    while not stop.is_set():
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=5)
            found.append(float(r.stdout.split()[0]))
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return
        stop.wait(0.2)


@torch.no_grad()
def bench(a, device, shape=(48, 176, 208), repeat=30):
    """
    效率比較：同一張 GPU、同一個影像大小、同樣的精度，只量網路本身。
    GFLOPs 由 PyTorch 的 FlopCounterMode 計算（乘與加分開算，1 MAC = 2 FLOPs）。
    """
    amp, fp16 = precision(device)
    light = dict(deep=128, wave=True)
    models = [("Med-DDPM", lambda: make_model("none", 1, device).denoise_fn, 2, (226, 25)),
              ("W4（非擴散）", lambda: create_model(**{**UNET, "in_channels": 1}).to(device), 1, (1,)),
              ("我們的輕量版", lambda: make_model("dec8", 4, device, **light).denoise_fn, 2, (25, 10, 5))]
    rows = []
    for name, build, channels, steps in models:
        net = build().eval()
        x, t = torch.randn(1, channels, *shape, device=device), torch.zeros(1, device=device, dtype=torch.long)
        with amp, FlopCounterMode(display=False) as counter:
            net(x, t)
        flops = counter.get_total_flops() / 1e9
        # 每圈監督的輸出層只在訓練時使用，不算進推論參數
        unused = sum(p.numel() for n, p in net.named_parameters() if "aux_head" in n)
        n_param = sum(p.numel() for p in net.parameters()) - unused
        for _ in range(3):
            with amp:
                net(x, t)
        sync(device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        stop, usage = threading.Event(), []
        watcher = threading.Thread(target=gpu_usage, args=(stop, usage), daemon=True)
        if device.type == "cuda":
            watcher.start()
        times = []
        for _ in range(repeat):
            tic = time.perf_counter()
            with amp:
                net(x, t)
            sync(device)
            times.append(time.perf_counter() - tic)
        stop.set()
        sec = float(np.median(times))
        mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else float("nan")
        use = float(np.mean(usage)) if usage else float("nan")
        for s in steps:
            rows.append({"model": name, "steps": s, "params_M": round(n_param / 1e6, 2), "GFLOPs_per_step": round(flops),
                         "TFLOPs_total": round(flops * s / 1000, 1), "sec_per_step": round(sec, 4),
                         "sec_per_volume": round(sec * s, 2), "peak_inference_GB": round(mem, 2),
                         "gpu_utilization_pct": round(use, 0) if usage else ""})
            r = rows[-1]
            print(f"{name} | {s:3d} 步 | 參數 {r['params_M']}M | 每步 {r['GFLOPs_per_step']} GFLOPs | 全程 {r['TFLOPs_total']} TFLOPs "
                  f"| 每筆 {r['sec_per_volume']} 秒 | 記憶體峰值 {r['peak_inference_GB']} GB | GPU 使用率 {r['gpu_utilization_pct']}%", flush=True)
        del net, x
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with open(Path(a.out) / "bench.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def catch_up(a, device):
    """補上還沒做的評分，例如較早版本的程式只測了 DDIM 的設定。"""
    if (HERE / "weights" / "wmh_MedDDPM.pt").exists():
        released(a, device)
    for f in sorted(Path(a.out).glob("*/ema.pt")):
        saved = torch.load(f, map_location="cpu", weights_only=True)["args"]
        b = copy.copy(a)
        b.place, b.loops, b.seed, b.split = saved["place"], saved["loops"], saved["seed"], "val"
        b.deep, b.wave = saved.get("deep", 256), saved.get("wave", False)
        b.step_aware = saved.get("step_aware", False)
        b.pred, b.weights = saved.get("pred", "eps"), "ema"
        run_eval(b, device)


def summary(a):
    print(f"\n{'設定':<18}{'取樣':<6}{'步數':>3}{'PSNR':>8}{'MAE':>9}{'病灶MAE':>9}{'秒/筆':>8}")
    for d in sorted(p for p in Path(a.out).glob("*") if p.is_dir()):
        rows = {}
        for f in sorted(d.glob("val_scores*.csv")):
            for r in csv.DictReader(open(f, encoding="utf-8-sig")):
                rows.setdefault((r["sampler"], int(r["steps"])), {})[r["case"]] = r
        for (sampler, s), m in sorted(rows.items()):
            v = [np.mean([float(r[k]) for r in m.values()]) for k in ("psnr", "mae", "lesion_mae", "seconds")]
            print(f"{d.name:<18}{sampler:<6}{s:>6}{v[0]:>9.2f}{v[1]:>9.4f}{v[2]:>10.4f}{v[3]:>9.1f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["train", "eval", "released", "w4", "bench", "summary"])
    p.add_argument("--place", choices=list(PLACES), default="none")
    p.add_argument("--loops", type=int, default=1)
    p.add_argument("--deep", type=int, default=256, help="最深層通道數；256 = 原版，128 = 輕量版")
    p.add_argument("--wave", action="store_true", help="在小波域運算")
    p.add_argument("--pred", choices=["eps", "x0", "v"], default="eps", help="網路預測什麼；Med-DDPM 是 eps")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-end", type=float, default=None, help="有設定時，學習率用餘弦曲線降到這個值")
    p.add_argument("--patch", default="48,144,144", help="訓練裁切大小，順序是 z,x,y")
    p.add_argument("--step-aware", action="store_true", help="loop 修正版：每一圈知道自己是第幾圈，更新幅度由模型學習")
    p.add_argument("--stop-at", type=int, default=None, help="提早停止的步數；學習率曲線仍照 --steps")
    p.add_argument("--aux-weight", type=float, default=0.1)
    p.add_argument("--probe-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--checkpoint", action="store_true", help="記憶體不足時使用，較慢但結果相同")
    p.add_argument("--ddim", default="5,10,25,50")
    p.add_argument("--ddpm", default=",".join(map(str, DDPM_STEPS)))
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--weights", choices=["ema", "best"], default="ema", help="評分用最後一版，或驗證 loss 最低的版本")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data", default=str(HERE / "data" / "data_flair"))
    p.add_argument("--out", default=str(HERE / "runs" / "wmh"))
    a = p.parse_args()
    a.ddpm_steps = [int(v) for v in a.ddpm.split(",")]
    if a.place == "none":
        a.loops, a.step_aware = 1, False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    if a.command == "train":
        train(a, device)
        run_eval(a, device)
        if (run_dir(a) / "best.pt").exists():
            a.weights = "best"
            run_eval(a, device)
    elif a.command == "eval":
        run_eval(a, device)
    elif a.command == "released":
        released(a, device)
    elif a.command == "w4":
        w4(a, device)
    elif a.command == "bench":
        bench(a, device)
    else:
        catch_up(a, device)
        summary(a)


if __name__ == "__main__":
    main()
