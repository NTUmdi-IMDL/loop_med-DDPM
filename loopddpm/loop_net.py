"""
可以選擇 loop 位置的 Med-DDPM U-Net，設定對齊 W4 repo 的 Med-DDPM baseline。

    none : 原版 Med-DDPM（bottleneck 用原本的 attention），作為 baseline
    mid  : loop 放在 bottleneck（解析度 1/16），取代原本的 attention
    dec8 : loop 放在 decoder 的 1/8 解析度，bottleneck 保留原本的 attention
    both : 兩個位置都放，各有自己的權重

deep：最深層（1/16）的通道數。原版是 256；輕量版用 128，bottleneck 保留但縮小。

wave：True 時，U-Net 在小波域運算。輸入先做一層 3D Haar 轉換，變成長寬高各一半、8 倍通道，
      輸出再轉回影像。Haar 是正交轉換，白雜訊轉換後仍是同樣強度的白雜訊，
      所以這等於在小波域做擴散（WDM / cWDM, Friedrich et al., 2024），
      而雜訊排程、取樣與評分都能和 Med-DDPM 完全相同。
"""
import torch
import torch.nn as nn

from diffusion_model.modules import timestep_embedding
from diffusion_model.unet import create_model

from .looped_unet import TransformerBlock, sincos_3d

UNET = dict(image_size=192, num_channels=64, num_res_blocks=1, in_channels=2, out_channels=1,
            channel_mult="1,1,2,3,4", attention_resolutions="16")
PLACES = {"none": (), "mid": ("mid",), "dec8": ("dec8",), "both": ("mid", "dec8")}


def _haar_matrix():
    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]]) / 2 ** 0.5
    return torch.einsum("ai,bj,ck->abcijk", h, h, h).reshape(8, 8)       # 列：LLL, LLH, ..., HHH


class Haar3D(nn.Module):
    """正交 3D Haar 小波轉換與反轉換。一律用 float32，避免混合精度造成誤差。"""

    def __init__(self):
        super().__init__()
        self.register_buffer("m", _haar_matrix(), persistent=False)

    def forward(self, x):                                      # (B, C, D, H, W) -> (B, 8C, D/2, H/2, W/2)
        B, C, D, H, W = x.shape
        with torch.autocast(x.device.type, enabled=False):
            v = x.float().view(B, C, D // 2, 2, H // 2, 2, W // 2, 2).permute(0, 1, 3, 5, 7, 2, 4, 6)
            v = torch.einsum("sk,bckdhw->bcsdhw", self.m, v.reshape(B, C, 8, D // 2, H // 2, W // 2))
            return v.reshape(B, 8 * C, D // 2, H // 2, W // 2)

    def inverse(self, y):
        B, C8, d, h, w = y.shape
        with torch.autocast(y.device.type, enabled=False):
            v = torch.einsum("sk,bcsdhw->bckdhw", self.m, y.float().view(B, C8 // 8, 8, d, h, w))
            v = v.view(B, C8 // 8, 2, 2, 2, d, h, w).permute(0, 1, 5, 2, 6, 3, 7, 4)
            return v.reshape(B, C8 // 8, 2 * d, 2 * h, 2 * w)


class Loop(nn.Module):
    """
        z_0     = LayerNorm(x)                 先統一尺度，否則位置編碼與更新量會被 x 的大數值蓋掉
        u_r     = z_r + pos + W z_0            每圈重新注入原始特徵
        z_(r+1) = z_r + (1/R) ( f(u_r, t) - u_r )     f 每一圈都是同一組權重
        輸出    = x + V LayerNorm(z_R)         V 初始為 0，一開始等於沒有加 loop

    step_aware（修正版）：上面的寫法每一圈看到的輸入幾乎相同，4 圈學成同一個更新，等於只跑 1 圈。
        z_(r+1) = z_r + a_r * ( f(u_r, t + e_r) - u_r )
        e_r：第 r 圈的編號，加到時間 t 的向量上，讓 block 知道現在是第幾圈（Dehghani et al., 2019）
        a_r：第 r 圈每個通道的更新幅度，由模型學習，初始為 1（LayerScale, Touvron et al., 2021）
    attention 與 MLP 仍然是同一組權重。
    """

    def __init__(self, dim, emb_dim, stride, loops, heads=4, aux_patch=2, step_aware=False):
        super().__init__()
        self.step_aware = step_aware
        self.stride, self.loops, self.aux_patch = stride, loops, aux_patch
        self.block = TransformerBlock(dim, heads, emb_dim)
        self.norm_in, self.norm_out = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.inject, self.proj_out = nn.Linear(dim, dim), nn.Linear(dim, dim)
        for m in (self.inject, self.proj_out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        # 每一圈都預測一張低解析度的乾淨影像，只在訓練時使用
        self.aux_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, aux_patch ** 3))
        if step_aware:
            self.loop_emb = nn.Parameter(torch.randn(loops, emb_dim) * 0.25)
            self.step_size = nn.Parameter(torch.ones(loops, dim))
        self.aux, self.off, self.out_ratio, self.same = [], False, None, None

    def forward(self, x, emb, origin):
        shape = x.shape[2:]
        z = z0 = self.norm_in(x.flatten(2).transpose(1, 2))
        start = [o / self.stride for o in origin]
        injected = sincos_3d(shape, z.shape[-1], z.device, start).to(z.dtype) + self.inject(z0)
        self.aux, first, same = [], None, []
        for r in range(self.loops):
            u = z + injected
            if self.step_aware:
                d = self.step_size[r] * (self.block(u, emb + self.loop_emb[r].to(emb.dtype)) - u)
            else:
                d = (self.block(u, emb) - u) / self.loops
            z = z + d
            if not self.training:                              # 診斷：每一圈的更新與第 1 圈的方向相似度，1 = 完全相同
                first = d if r == 0 else first
                same.append(nn.functional.cosine_similarity(first.float(), d.float(), dim=-1).mean())
            if self.training:
                p = self.aux_patch
                y = self.aux_head(z).view(len(z), *shape, p, p, p)
                self.aux.append(y.permute(0, 1, 4, 2, 5, 3, 6).reshape(len(z), 1, *(n * p for n in shape)))
        self.same = same
        if self.off:
            return x
        out = self.proj_out(self.norm_out(z)).transpose(1, 2).reshape(x.shape)
        self.out_ratio = (out.detach().float().norm() / x.detach().float().norm()).item() if not self.training else None
        return x + out


class LoopUNet(nn.Module):
    def __init__(self, place="none", loops=1, use_checkpoint=False, deep=256, wave=False, step_aware=False):
        super().__init__()
        if deep % 64:
            raise ValueError("deep 必須是 64 的倍數")
        self.haar = Haar3D() if wave else None
        cfg = {**UNET, "channel_mult": f"1,1,2,3,{deep // 64}"}
        if wave:                                               # 影像已縮小一半，少一次下採樣，最深層同樣是 1/16
            cfg.update(channel_mult=f"1,2,3,{deep // 64}", in_channels=16, out_channels=8)
        self.unet = create_model(use_checkpoint=use_checkpoint, **cfg)
        emb, ch = UNET["num_channels"] * 4, UNET["num_channels"]
        self.loops = nn.ModuleDict()
        if "mid" in PLACES[place]:
            self.unet.middle_block[1] = nn.Identity()
            self.loops["mid"] = Loop(deep, emb, 16, loops, step_aware=step_aware)
        if "dec8" in PLACES[place]:
            self.loops["dec8"] = Loop(ch * 3, emb, 8, loops, step_aware=step_aware)
        self.zero_bottleneck = False

    def forward(self, x, t, origin=(0, 0, 0)):
        net = self.unet
        if self.haar is not None:
            x = self.haar(x)
        emb = net.time_embed(timestep_embedding(t, net.model_channels))
        h, skips = x, []
        for m in net.input_blocks:
            h = m(h, emb)
            skips.append(h)
        for i, m in enumerate(net.middle_block):
            if i == 1 and "mid" in self.loops:
                h = self.loops["mid"](h, emb, origin)
            else:
                h = m(h, emb) if i != 1 else m(h)
        if self.zero_bottleneck:
            h = torch.zeros_like(h)
        for i, m in enumerate(net.output_blocks):
            h = m(torch.cat([h, skips.pop()], dim=1), emb)
            if i == 2 and "dec8" in self.loops:                # output_blocks[2] 是 decoder 在 1/8 解析度的第一層
                h = self.loops["dec8"](h, emb, origin)
        h = net.out(h.float())
        return h if self.haar is None else self.haar.inverse(h)
