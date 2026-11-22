"""Per-region evaluation of missing-modality synthesis.

Image metrics over the whole brain are inflated by the anatomy that the target shares with the inputs (T1CE looks like T1
everywhere except where gadolinium enhances). The regions below show where a generator actually adds something; the
`copy_predictor` baseline ("use one input modality as the missing one") shows how much of the score comes for free."""
from __future__ import annotations

from typing import Callable

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from brain_mri.models.losses import masked_ssim

REGION_NAMES = ("brain", "healthy brain", "tumour (WT)", "ET", "RC")


def region_masks(brain: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
    """brain (B,1,H,W) float, labels (B,1,H,W) long -> float masks (inside the brain)."""
    return {"brain": brain, "healthy brain": brain * (labels == 0).float(), "tumour (WT)": brain * (labels > 0).float(),
            "ET": brain * (labels == 3).float(), "RC": brain * (labels == 4).float()}


def regression_predictor(net: torch.nn.Module, device) -> Callable:
    net.eval()

    @torch.no_grad()
    def predict(inputs: torch.Tensor, brain: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"):
            out = net(inputs.contiguous(memory_format=torch.channels_last))
        return out.float() * brain
    return predict


def copy_predictor(channel: int) -> Callable:
    """Baseline: the missing modality is replaced by input channel `channel` (e.g. T1 for T1CE)."""
    return lambda inputs, brain: inputs[:, channel:channel + 1] * brain


@torch.no_grad()
def evaluate_models(predictors: dict[str, Callable], loader: DataLoader, device, data_range: float = 6.0) -> pd.DataFrame:
    """loader yields (inputs, target, brain, labels). Returns one row per (model, region): MAE, PSNR, SSIM (pixel-weighted)."""
    acc = {m: {r: dict(abs=0.0, sq=0.0, n=0.0, ssim=0.0) for r in REGION_NAMES} for m in predictors}
    for inputs, target, brain, labels in tqdm(loader, desc="Evaluation"):
        inputs, target, brain, labels = (t.to(device, non_blocking=True) for t in (inputs, target, brain, labels))
        masks = region_masks(brain, labels)
        for name, predict in predictors.items():
            pred = predict(inputs, brain).float()
            for region, m in masks.items():
                n = m.sum().item()
                if n == 0:
                    continue
                a = acc[name][region]
                d = (pred - target) * m
                a["abs"] += d.abs().sum().item(); a["sq"] += (d ** 2).sum().item(); a["n"] += n
                a["ssim"] += masked_ssim(pred, target, m, data_range=data_range).item() * n      # masked_ssim = sum / n  ->  pixel-weighted mean
    rows = []
    for name in predictors:
        for region in REGION_NAMES:
            a = acc[name][region]
            n = a["n"]
            mse = a["sq"] / n if n else float("nan")
            rows.append(dict(model=name, region=region, MAE=a["abs"] / n if n else float("nan"),
                             PSNR=10 * torch.log10(torch.tensor(data_range ** 2 / max(mse, 1e-12))).item() if n else float("nan"),
                             SSIM=a["ssim"] / n if n else float("nan"), pixels=int(n)))
    return pd.DataFrame(rows)
