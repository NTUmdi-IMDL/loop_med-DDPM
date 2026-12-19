"""LoopMedDDPM：在 Med-DDPM 的 3D U-Net bottleneck 加入 looped transformer。"""
import sys
from pathlib import Path

# 讓程式找得到原版 Med-DDPM（原始碼完全沒有改動）
_MED = Path(__file__).resolve().parent.parent / "med-ddpm"
if not (_MED / "diffusion_model" / "unet.py").exists():
    raise FileNotFoundError(f"找不到原版 Med-DDPM：{_MED}")
if str(_MED) not in sys.path:
    sys.path.insert(0, str(_MED))
