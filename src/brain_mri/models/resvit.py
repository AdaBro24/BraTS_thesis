"""ResViT-style hybrid CNN-transformer generator for missing-modality synthesis.

Idea of ResViT (Dalmaz et al., 2022): a convolutional encoder-decoder whose bottleneck consists of *aggregated residual
transformer* (ART) blocks, each combining a residual convolutional module (local detail) with a transformer module (global
context) and fusing them with a 1x1 channel-compression convolution. This is a re-implementation of that idea for our
setting, **not** the official network: no ImageNet-pretrained ViT and no two-stage training, and U-Net style skip
connections are added around the bottleneck so that the anatomy of the available modalities is copied through easily
(as in the `Unet_Generator` it is compared with). Same interface as `Unet_Generator`: 3 modalities in, 1 modality out
(linear output, no activation, because z-scored intensities are unbounded).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(32 if c % 32 == 0 else 8, c)


class ConvResBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.body = nn.Sequential(_gn(cin), nn.SiLU(), nn.Conv2d(cin, cout, 3, padding=1),
                                  _gn(cout), nn.SiLU(), nn.Conv2d(cout, cout, 3, padding=1))
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.body(x)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block (multi-head self-attention + MLP) on a token sequence (B, N, C)."""

    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 4.0):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))
        return x + self.mlp(self.n2(x))


class ARTBlock(nn.Module):
    """Aggregated residual transformer block: residual conv module -> transformer module -> 1x1 aggregation (+ identity)."""

    def __init__(self, dim: int, heads: int = 8):
        super().__init__()
        self.res = ConvResBlock(dim, dim)
        self.vit = TransformerBlock(dim, heads)
        self.agg = nn.Conv2d(2 * dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.res(x)
        b, c, h, w = r.shape
        t = self.vit(r.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(b, c, h, w)
        return x + self.agg(torch.cat([r, t], dim=1))


class ResViTGenerator(nn.Module):
    """Encoder (224 -> 112 -> 56 -> 28 for the default `mults`) -> `n_art` ART blocks at the lowest resolution -> decoder."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_features: int = 64, mults=(1, 2, 4, 8),
                 n_art: int = 4, heads: int = 8, img_size: int = 224):
        super().__init__()
        chans = [base_features * m for m in mults]
        self.stem = nn.Sequential(nn.Conv2d(in_channels, chans[0], 3, padding=1), ConvResBlock(chans[0], chans[0]))
        self.down = nn.ModuleList([nn.Sequential(nn.Conv2d(chans[i], chans[i + 1], 3, stride=2, padding=1),
                                                 ConvResBlock(chans[i + 1], chans[i + 1])) for i in range(len(chans) - 1)])
        tokens = img_size // 2 ** (len(chans) - 1)
        self.pos = nn.Parameter(torch.zeros(1, chans[-1], tokens, tokens))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.art = nn.Sequential(*[ARTBlock(chans[-1], heads) for _ in range(n_art)])
        self.up = nn.ModuleList([nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(chans[i + 1], chans[i], 3, padding=1))
                                 for i in reversed(range(len(chans) - 1))])
        self.dec = nn.ModuleList([ConvResBlock(2 * chans[i], chans[i]) for i in reversed(range(len(chans) - 1))])
        self.head = nn.Sequential(_gn(chans[0]), nn.SiLU(), nn.Conv2d(chans[0], out_channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        h = self.stem(x)
        for down in self.down:
            skips.append(h)
            h = down(h)
        pos = self.pos if self.pos.shape[-2:] == h.shape[-2:] else F.interpolate(self.pos, size=h.shape[-2:], mode="bicubic", align_corners=False)
        h = self.art(h + pos)
        for up, dec in zip(self.up, self.dec):
            h = dec(torch.cat([up(h), skips.pop()], dim=1))
        return self.head(h)
