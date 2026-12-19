"""Put the trained checkpoints of the paper where tools/paper_eval.py looks for them (runs/v2/<run>/best.pt).
The checkpoints are stored with Git LFS in checkpoints/. If `git clone` already fetched them, they are copied;
otherwise they are downloaded from GitHub. Each file is checked against its MD5.

    python scripts/get_checkpoints.py            # all six runs (tools/paper_eval.py needs all of them)
    python scripts/get_checkpoints.py --ours     # only the three seeds of our model

While the repository is private, set GITHUB_TOKEN to a token that can read it.
The Med-DDPM baseline weights are downloaded by wmh.py itself (WEIGHT_URL in wmh.py).
"""
import argparse
import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "NTUmdi-IMDL/loop_med-DDPM"
URL = f"https://media.githubusercontent.com/media/{REPO}/main/checkpoints/"
LOCAL = ROOT / "checkpoints"

# release asset -> (run folder used by tools/paper_eval.py, MD5)
OURS = {
    "wmh_loop_s42.pt": ("wave_deep128_dec8_R4_x0_aware", "9144d12eb98bdd267380add38ca9cc2a"),
    "wmh_loop_s43.pt": ("wave_deep128_dec8_R4_x0_aware_s43", "3100033b3c008a28dddfe85519c38114"),
    "wmh_loop_s44.pt": ("wave_deep128_dec8_R4_x0_aware_s44", "0517eef620756dab989ac0a98366daa9"),
}
NOLOOP = {
    "wmh_noloop_s42.pt": ("wave_deep128_none_x0", "3f9bb89ccfb7fc96166d6c649d19a81d"),
    "wmh_noloop_s43.pt": ("wave_deep128_none_x0_s43", "82595d7895dbb3504088a48452a0bf78"),
    "wmh_noloop_s44.pt": ("wave_deep128_none_x0_s44", "1fc5391f48f188dc386f6b4d63d4011c"),
}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name, folder, digest):
    dst = ROOT / "runs" / "v2" / folder / "best.pt"
    if dst.exists() and md5(dst) == digest:
        print(f"{name}: already there")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = LOCAL / name
    if src.exists() and md5(src) == digest:               # fetched by git clone (Git LFS)
        shutil.copyfile(src, dst)
        print(f"{name}: copied from checkpoints/")
        return
    req = urllib.request.Request(URL + name)
    if os.environ.get("GITHUB_TOKEN"):
        req.add_header("Authorization", "token " + os.environ["GITHUB_TOKEN"])
    part = dst.with_suffix(".part")
    print(f"{name}: downloading to {dst.relative_to(ROOT)}", flush=True)
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
    if md5(part) != digest:
        part.unlink()
        raise SystemExit(f"{name}: MD5 mismatch, download again")
    part.replace(dst)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ours", action="store_true", help="only our model, without the runs without the loop")
    a = p.parse_args()
    for name, (folder, digest) in {**OURS, **({} if a.ours else NOLOOP)}.items():
        fetch(name, folder, digest)


if __name__ == "__main__":
    main()
