"""
原版 Med-DDPM 的 bottleneck： ResBlock -> AttentionBlock       -> ResBlock
本專案的 bottleneck：         ResBlock -> LoopedTransformer x R -> ResBlock

其他部分（encoder、decoder、skip connection）都沿用原版。
R = 1 是對照組 A，R = 4 是實驗組 B，兩者參數量完全相同。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from diffusion_model import modules as med_modules
from diffusion_model.modules import timestep_embedding
from diffusion_model.unet import create_model


# 原版自製的 checkpoint 在反向傳播重算時不會恢復 autocast，
# 開混合精度會出現 dtype 不符的錯誤，所以換成 PyTorch 內建的版本。
def _safe_checkpoint(func, inputs, params, flag):
    if flag and torch.is_grad_enabled():
        return torch_checkpoint(func, *inputs, use_reentrant=False)
    return func(*inputs)


med_modules.checkpoint = _safe_checkpoint


def sincos_3d(shape, dim, device, start=(0, 0, 0)):
    """
    固定的 3D 正弦位置編碼，讓 transformer 知道每個 token 在腦中的位置。
    start：裁切訓練時，這一塊在完整影像中的起點（以 token 為單位），
    這樣訓練用小塊、推論用整顆頭時，位置編碼才會一致。
    """
    per_axis = dim // 6 * 2
    freq = torch.exp(-torch.arange(0, per_axis, 2, device=device).float()
                     / per_axis * torch.log(torch.tensor(10000.0, device=device)))
    parts = []
    for axis, n in enumerate(shape):
        a = (torch.arange(n, device=device).float() + start[axis])[:, None] * freq[None]
        e = torch.cat([a.sin(), a.cos()], dim=-1)              # (n, per_axis)
        view = [1, 1, 1, per_axis]
        view[axis] = n
        parts.append(e.view(view).expand(*shape, per_axis))
    pos = torch.cat(parts, dim=-1).reshape(-1, per_axis * 3)
    return F.pad(pos, (0, dim - pos.shape[-1]))[None]          # (1, token 數, dim)


class TransformerBlock(nn.Module):
    """標準 transformer block，用 adaLN-Zero（Peebles & Xie, DiT）注入去噪時間 t。"""

    def __init__(self, dim, heads, emb_dim, mlp_ratio=4):
        super().__init__()
        assert dim % heads == 0, "通道數必須能被 heads 整除"
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(),
                                 nn.Linear(dim * mlp_ratio, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(emb_dim, dim * 6))
        # 初始時 gate = 0，整個 block 等於「什麼都不改」，訓練起步比較穩
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x, emb):
        s1, b1, g1, s2, b2, g2 = self.ada(emb)[:, None].chunk(6, dim=-1)
        h = self.norm1(x) * (1 + s1) + b1
        B, N, C = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
        x = x + g1 * self.proj(h)
        x = x + g2 * self.mlp(self.norm2(x) * (1 + s2) + b2)
        return x


class LoopedTransformer(nn.Module):
    """
    同一組權重重複執行 R 圈：

        u_r     = z_r + pos + W * z_0          (每圈重新注入原始特徵)
        z_(r+1) = z_r + eps * ( f(u_r, t) - u_r )

    eps 預設為 1/R：共享權重時各圈的更新方向相近，會接近線性累積，
    除以 R 可以讓跑 4 圈與跑 1 圈的總更新量維持在同一個量級。
    """

    def __init__(self, dim, emb_dim, loops=4, layers=1, heads=4, eps=None,
                 out_channels=1, aux_patch=2):
        super().__init__()
        self.loops, self.eps = loops, eps
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads, emb_dim) for _ in range(layers)])
        self.inject = nn.Linear(dim, dim)
        nn.init.zeros_(self.inject.weight)
        nn.init.zeros_(self.inject.bias)
        # 輔助輸出：每一圈都預測一張低解析度的乾淨影像，只在訓練時使用
        self.aux_patch, self.out_channels = aux_patch, out_channels
        self.aux_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, out_channels * aux_patch ** 3))
        self.aux_outputs, self.norms, self.updates = [], [], []
        self.bypass = False                                    # 診斷用：True 時整個 loop 不作用

    def _aux(self, z, shape):
        B, p, c = z.shape[0], self.aux_patch, self.out_channels
        D, H, W = shape
        y = self.aux_head(z).view(B, D, H, W, c, p, p, p)
        return y.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(B, c, D * p, H * p, W * p)

    def forward(self, x, emb):
        shape = x.shape[2:]
        z = z0 = x.flatten(2).transpose(1, 2)                  # (B, token 數, C)
        pos = sincos_3d(shape, z.shape[-1], z.device).to(z.dtype)
        injected = pos + self.inject(z0)
        eps = self.eps if self.eps is not None else 1.0 / self.loops
        self.aux_outputs, self.norms, self.updates = [], [z.detach().float().norm(dim=-1).mean()], []
        for _ in range(self.loops):
            u = h = z + injected
            for block in self.blocks:
                h = block(h, emb)
            step = eps * (h - u)
            self.updates.append((step.detach().float().norm(dim=-1) / z.detach().float().norm(dim=-1)).mean())
            z = z + step
            self.norms.append(z.detach().float().norm(dim=-1).mean())
            if self.training:
                self.aux_outputs.append(self._aux(z, shape))
        if self.bypass:
            return x
        return z.transpose(1, 2).reshape(x.shape)


class LoopedMedDDPM(nn.Module):
    """把原版 U-Net 的中間 AttentionBlock 換成 LoopedTransformer。"""

    def __init__(self, image_size=64, num_channels=64, num_res_blocks=1, in_channels=3,
                 out_channels=1, channel_mult="", attention_resolutions="16",
                 loops=4, layers=1, heads=4, eps=None):
        super().__init__()
        self.unet = create_model(image_size, num_channels, num_res_blocks,
                                 channel_mult=channel_mult,
                                 attention_resolutions=attention_resolutions,
                                 in_channels=in_channels, out_channels=out_channels)
        dim = self.unet.middle_block[1].channels
        self.unet.middle_block[1] = nn.Identity()              # 移除原本的 attention
        self.loop = LoopedTransformer(dim, num_channels * 4, loops, layers, heads, eps, out_channels)
        self.zero_bottleneck = False                           # 診斷用：True 時只剩 skip connection

    def forward(self, x, t):
        net = self.unet
        emb = net.time_embed(timestep_embedding(t, net.model_channels))
        h, skips = x, []
        for m in net.input_blocks:
            h = m(h, emb)
            skips.append(h)
        h = net.middle_block[0](h, emb)                        # ResBlock
        h = self.loop(h, emb)                                  # looped transformer
        h = net.middle_block[2](h, emb)                        # ResBlock
        if self.zero_bottleneck:
            h = torch.zeros_like(h)
        for m in net.output_blocks:
            h = m(torch.cat([h, skips.pop()], dim=1), emb)
        return net.out(h.float())
