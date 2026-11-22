"""Conditional diffusion model for missing-modality synthesis (Palette-style image-to-image diffusion).

The network sees the noisy target modality together with the three available modalities (concatenated channels) and
the diffusion time, and predicts the *velocity* v (Salimans & Ho, 2022). Time is continuous, t in [0, 1], with the cosine
schedule alpha_bar(t) = cos(pi t / 2)^2, so

    x_t = sqrt(ab) * x0 + sqrt(1 - ab) * eps,    v = sqrt(ab) * eps - sqrt(1 - ab) * x0,
    x0  = sqrt(ab) * x_t - sqrt(1 - ab) * v,     eps = sqrt(1 - ab) * x_t + sqrt(ab) * v.

Everything is restricted to the brain mask: the noisy image is multiplied by the mask (the background of the data is
exactly 0), the loss is computed inside the mask only and the predicted x0 is re-masked in every sampling step. Sampling is
deterministic DDIM with a free number of steps (the network is trained once, the number of steps is chosen at test time).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of continuous time t in [0, 1] -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


def _groups(channels: int) -> int:
    return 32 if channels % 32 == 0 else 8


class ResBlock(nn.Module):
    """GroupNorm-SiLU-conv x2 with the time embedding injected as scale and shift (FiLM)."""

    def __init__(self, cin: int, cout: int, emb_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(cin), cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * cout)
        self.norm2 = nn.GroupNorm(_groups(cout), cout)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        nn.init.zeros_(self.conv2.weight), nn.init.zeros_(self.conv2.bias)       # block starts as identity
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(self.drop(F.silu(h)))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    def __init__(self, channels: int, heads: int = 8):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(_groups(channels), channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight), nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).transpose(-1, -2).unbind(1)
        out = F.scaled_dot_product_attention(q, k, v)                             # (B, heads, HW, d)
        return x + self.proj(out.transpose(-1, -2).reshape(b, c, h, w))


class ConditionalDiffusionUNet(nn.Module):
    """U-Net of DDPM / ADM type. in_channels = 1 (noisy target) + 3 (condition); the output is the velocity (1 channel).

    With the defaults and 224 x 224 inputs the resolutions are 224 / 112 / 56 / 28, attention (tokens = 784) is used at the
    lowest resolution and in the middle block."""

    def __init__(self, in_channels: int = 4, out_channels: int = 1, base: int = 64, mults=(1, 2, 4, 8),
                 n_res: int = 2, attn_levels=(3,), heads: int = 8, dropout: float = 0.0):
        super().__init__()
        emb_dim = base * 4
        self.base = base
        self.time_mlp = nn.Sequential(nn.Linear(base, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.conv_in = nn.Conv2d(in_channels, base, 3, padding=1)

        self.down = nn.ModuleList()
        skip_ch = [base]
        ch = base
        for level, m in enumerate(mults):
            for _ in range(n_res):
                self.down.append(nn.ModuleList([ResBlock(ch, base * m, emb_dim, dropout),
                                                SelfAttention2d(base * m, heads) if level in attn_levels else nn.Identity()]))
                ch = base * m
                skip_ch.append(ch)
            if level < len(mults) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(ch, ch, 3, stride=2, padding=1)]))
                skip_ch.append(ch)

        self.mid = nn.ModuleList([ResBlock(ch, ch, emb_dim, dropout), SelfAttention2d(ch, heads), ResBlock(ch, ch, emb_dim, dropout)])

        self.up = nn.ModuleList()
        for level, m in reversed(list(enumerate(mults))):
            for i in range(n_res + 1):
                self.up.append(nn.ModuleList([ResBlock(ch + skip_ch.pop(), base * m, emb_dim, dropout),
                                              SelfAttention2d(base * m, heads) if level in attn_levels else nn.Identity(),
                                              nn.Identity()]))
                ch = base * m
                if level > 0 and i == n_res:
                    self.up[-1][2] = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ch, ch, 3, padding=1))
        self.norm_out = nn.GroupNorm(_groups(ch), ch)
        self.conv_out = nn.Conv2d(ch, out_channels, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight), nn.init.zeros_(self.conv_out.bias)

    def forward(self, x_noisy: torch.Tensor, cond: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        emb = self.time_mlp(timestep_embedding(t, self.base).to(x_noisy.dtype))
        h = self.conv_in(torch.cat([x_noisy, cond], dim=1))
        skips = [h]
        for blocks in self.down:
            if len(blocks) == 1:
                h = blocks[0](h)
            else:
                h = blocks[1](blocks[0](h, emb))
            skips.append(h)
        h = self.mid[2](self.mid[1](self.mid[0](h, emb)), emb)
        for res, attn, up in self.up:
            h = up(attn(res(torch.cat([h, skips.pop()], dim=1), emb)))
        return self.conv_out(F.silu(self.norm_out(h)))


def _ab(t: torch.Tensor) -> torch.Tensor:
    return torch.cos(0.5 * math.pi * t) ** 2


class VelocityDiffusion:
    """Training loss and DDIM sampler of the conditional velocity-prediction diffusion model."""

    def __init__(self, x0_clip: tuple[float, float] = (-4.0, 8.0)):
        self.x0_clip = x0_clip           # z-scored intensities; keeps the few-step sampler from drifting far out of range

    @staticmethod
    def _bc(x: torch.Tensor) -> torch.Tensor:
        return x[:, None, None, None]

    def loss(self, model: nn.Module, cond: torch.Tensor, x0: torch.Tensor, mask: torch.Tensor,
             t: torch.Tensor | None = None, noise: torch.Tensor | None = None) -> torch.Tensor:
        """Mean squared error of the predicted velocity inside the brain mask."""
        b = x0.shape[0]
        t = torch.rand(b, device=x0.device) if t is None else t
        noise = torch.randn_like(x0) if noise is None else noise
        ab = self._bc(_ab(t))
        x_t = (ab.sqrt() * x0 + (1 - ab).sqrt() * noise) * mask
        v = (ab.sqrt() * noise - (1 - ab).sqrt() * x0)
        with torch.autocast(device_type=x0.device.type, dtype=torch.bfloat16, enabled=x0.device.type == "cuda"):
            pred = model(x_t, cond, t)
        return (((pred.float() - v) ** 2) * mask).sum() / mask.sum().clamp(min=1.0)

    @torch.no_grad()
    def sample(self, model: nn.Module, cond: torch.Tensor, mask: torch.Tensor, steps: int = 20,
               generator: torch.Generator | None = None) -> torch.Tensor:
        """Deterministic DDIM sampling (eta = 0). Returns the synthesised modality, (B, 1, H, W), zero outside the brain."""
        device = cond.device
        b = cond.shape[0]
        x = torch.randn(mask.shape, device=device, generator=generator) * mask
        ts = torch.linspace(1.0, 0.0, steps + 1, device=device)
        x0 = x
        for i in range(steps):
            t, t_next = ts[i].expand(b), ts[i + 1].expand(b)
            ab, ab_next = self._bc(_ab(t)), self._bc(_ab(t_next))
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                v = model(x, cond, t).float()
            x0 = ((ab.sqrt() * x - (1 - ab).sqrt() * v) * mask).clamp(*self.x0_clip) * mask
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt().clamp(min=1e-4)
            x = (ab_next.sqrt() * x0 + (1 - ab_next).sqrt() * eps) * mask
        return x0
