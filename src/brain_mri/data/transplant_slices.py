"""Tumour *transplant* augmentation for the rare BraTS classes (ET = 3, RC = 4): the real tissue of a tumour is cut out of
a source slice and pasted into the brain of another patient.

It is the no-generator counterpart of `synthetic_slices.SynthCondDataset` + the label-to-image GAN: the placement of the
label map is identical (same rotation / scaling / flip / relocation, same donor selection), but the tumour *texture* is
the real image content of the source slice instead of a generated one. Labels are exact by construction.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from brain_mri.data.synthetic_slices import (SynthCondDataset, _centroid, _dilate, _norm, _theta, _warp)


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of (1,H,W)."""
    if sigma <= 0:
        return x
    r = max(1, int(round(3 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32) / sigma) ** 2)
    k = k / k.sum()
    y = F.conv2d(F.pad(x[None], (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return y[0]


class TransplantDataset(SynthCondDataset):
    """(image (4,H,W) float32, mask (H,W) long): a real tumour (with `margin_px` of its surrounding tissue) transplanted
    into another patient's brain. Sample i is reproducible (seeded by i).

    The donor may keep a small tumour of its own (`donor_tumour_max` pixels): inside the pasted region the new tumour
    replaces it, outside the donor's own labels are kept, so image and mask always agree."""

    def __init__(self, volume_dir, index, n_samples: int, seed: int = 0, margin_px: int = 3, feather_sigma: float = 2.0, **kw):
        super().__init__(volume_dir, index, n_samples, seed=seed, **kw)
        self.margin_px, self.feather_sigma = margin_px, feather_sigma

    def sample(self, idx: int) -> dict:
        rng = np.random.default_rng(self.seed * 1_000_003 + idx)
        for _ in range(30):
            source = self.sources.iloc[int(rng.integers(len(self.sources)))]
            donor = self._pick_donor(rng, source)
            if donor is None:
                continue
            s_image, s_mask = self.src.get(source["patient"], int(source["z"]))
            d_image, d_mask = self.src.get(donor["patient"], int(donor["z"]))
            s_image = torch.from_numpy(s_image)
            d_image, d_mask = torch.from_numpy(d_image), torch.from_numpy(d_mask.astype(np.int64))
            brain = (d_image != 0).any(dim=0, keepdim=True).float()
            inner = -F.max_pool2d(-brain[None], 41, 1, 20)[0, 0] > 0
            ys, xs = torch.nonzero(inner, as_tuple=True)
            if len(ys) == 0:
                continue
            j = int(rng.integers(len(ys)))
            target = _norm(torch.stack([xs[j].float(), ys[j].float()]), brain.shape[-1])
            m = torch.from_numpy(s_mask.astype(np.float32))[None]
            theta = _theta(math.radians(rng.uniform(-25, 25)), rng.uniform(0.85, 1.2), bool(rng.random() < 0.5),
                           _centroid(m[0]), target)
            new = (_warp(m, theta, "nearest")[0].round().long()) * brain[0].long()
            kept = (new > 0).sum().item() / max((m > 0).sum().item(), 1)
            rare = ((new == 3) | (new == 4)).sum().item()
            if kept >= 0.9 and rare >= self.rare_min_px // 2:
                break
        else:
            return self.sample((idx + 1) % self.n_samples)

        warped = _warp(s_image, theta, "bilinear")
        src_brain = _warp((s_image != 0).any(dim=0, keepdim=True).float(), theta, "nearest")     # no black holes from the source background
        core = _dilate((new > 0).float()[None], self.margin_px) * brain * src_brain
        alpha = (_blur(core, self.feather_sigma) * brain).clamp(0, 1)
        alpha = torch.maximum(alpha, core)                          # fully replaced inside the core, soft only at its border
        image = brain * (alpha * warped + (1 - alpha) * d_image)
        mask = torch.where(core[0] > 0, new, d_mask)
        return {"image": image, "mask": mask, "donor": d_image, "source_id": f"{source['patient']}:{int(source['z'])}",
                "donor_id": f"{donor['patient']}:{int(donor['z'])}"}

    def __getitem__(self, idx: int):
        s = self.sample(idx)
        return s["image"], s["mask"]
