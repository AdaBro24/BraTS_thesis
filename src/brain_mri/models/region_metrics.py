"""Per-patient region metrics of BraTS 2024 (WT / TC / ET / RC): Dice and HD95 with the BraTS empty-mask convention."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

REGIONS = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,), "RC": (4,)}
HD95_PENALTY = 374.0       # BraTS value when only one of the two masks is empty


def dice_binary(p: np.ndarray, g: np.ndarray) -> float:
    total = p.sum() + g.sum()
    return 1.0 if total == 0 else float(2.0 * (p & g).sum() / total)


def hd95_binary(p: np.ndarray, g: np.ndarray) -> float:
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        return HD95_PENALTY
    union = p | g
    box = tuple(slice(max(idx[0] - 1, 0), idx[-1] + 2)
                for idx in (np.flatnonzero(union.any(axis=ax)) for ax in ((1, 2), (0, 2), (0, 1))))
    p, g = p[box], g[box]
    surf_p, surf_g = p & ~binary_erosion(p), g & ~binary_erosion(g)
    d_to_g, d_to_p = distance_transform_edt(~surf_g), distance_transform_edt(~surf_p)
    return float(np.percentile(np.concatenate([d_to_g[surf_p], d_to_p[surf_g]]), 95))


def scan_rows(pred: np.ndarray, gt: np.ndarray, with_hd95: bool = True) -> list[dict]:
    """One row per region for a (Z,H,W) label prediction and ground truth."""
    rows = []
    for region, labels in REGIONS.items():
        p, g = np.isin(pred, labels), np.isin(gt, labels)
        rows.append(dict(region=region, gt_present=bool(g.any()), dice=dice_binary(p, g),
                         hd95=hd95_binary(p, g) if with_hd95 else np.nan))
    return rows
