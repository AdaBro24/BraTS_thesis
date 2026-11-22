"""Whole-volume inference for patch-based 3D models (and the 2D model, slice by slice)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def _starts(dim: int, patch: int, stride: int) -> list[int]:
    if dim <= patch:
        return [0]
    starts = list(range(0, dim - patch + 1, stride))
    if starts[-1] != dim - patch:
        starts.append(dim - patch)
    return starts


def _importance_map(patch_size: tuple[int, int, int], device) -> torch.Tensor:
    """Gaussian weights: voxels near the patch centre count more than those at the border."""
    axes = []
    for p in patch_size:
        c = torch.arange(p, device=device, dtype=torch.float32) - (p - 1) / 2
        axes.append(torch.exp(-(c ** 2) / (2 * (p / 8) ** 2)))
    w = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    return (w / w.max()).clamp_min(1e-3)


@torch.no_grad()
def sliding_window_probs(
    model: nn.Module,
    image: torch.Tensor,
    patch_size: tuple[int, int, int] = (96, 96, 96),
    overlap: float = 0.5,
    batch_size: int = 4,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Softmax probabilities (C, Z, H, W) for a whole volume `image` (4, Z, H, W), on CPU, float32."""
    device = torch.device(device)
    model.eval()
    _, *spatial = image.shape
    pads = [max(p - s, 0) for p, s in zip(patch_size, spatial)]
    # zero padding == background, same as in training
    padded = torch.nn.functional.pad(image, (0, pads[2], 0, pads[1], 0, pads[0]))
    Z, H, W = padded.shape[1:]

    strides = [max(int(p * (1 - overlap)), 1) for p in patch_size]
    coords = [(z, y, x)
              for z in _starts(Z, patch_size[0], strides[0])
              for y in _starts(H, patch_size[1], strides[1])
              for x in _starts(W, patch_size[2], strides[2])]

    weight = _importance_map(patch_size, device)
    probs_sum, weight_sum = None, torch.zeros((Z, H, W), device=device)
    padded = padded.to(device)
    pz, py, px = patch_size

    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        batch = torch.stack([padded[:, z:z + pz, y:y + py, x:x + px] for z, y, x in chunk])
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(batch.contiguous(memory_format=torch.channels_last_3d))
        out = out.float().softmax(dim=1)
        if probs_sum is None:
            probs_sum = torch.zeros((out.shape[1], Z, H, W), device=device)
        for (z, y, x), o in zip(chunk, out):
            probs_sum[:, z:z + pz, y:y + py, x:x + px] += o * weight
            weight_sum[z:z + pz, y:y + py, x:x + px] += weight

    probs = probs_sum / weight_sum
    return probs[:, :spatial[0], :spatial[1], :spatial[2]].cpu()


@torch.no_grad()
def slicewise_probs_2d(
    model: nn.Module,
    image: torch.Tensor,
    batch_size: int = 64,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Softmax probabilities (C, Z, H, W) of a 2D model applied to each axial slice of (4, Z, H, W)."""
    device = torch.device(device)
    model.eval()
    outs = []
    for i in range(0, image.shape[1], batch_size):
        x = image[:, i:i + batch_size].permute(1, 0, 2, 3).to(device, memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        outs.append(logits.float().softmax(dim=1).cpu())
    return torch.cat(outs).permute(1, 0, 2, 3)
