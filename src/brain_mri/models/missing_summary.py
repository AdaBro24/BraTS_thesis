"""Summary table of the missing-modality experiment (notebook 14), built from the per-patient CSV files.

One row per (missing modality, region): Dice of R (4 real), M (3 channels), the gap R - M, the gain of every
synthetic modality over M (S ... - M). The plug-in tests of R (zeros / copy / synthetic image, no retraining) stay
in the per-patient CSV files but are not part of this table.
"""

from pathlib import Path

import numpy as np
import pandas as pd

GENERATORS = ("U-Net", "pix2pix", "ResViT", "diffusion")


def load_target(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    return d[d["gt_present"]].groupby(["arm", "patient", "region"], as_index=False)["dice"].mean()


def _arm_dice(d: pd.DataFrame, arm_mask: pd.Series, region: str) -> pd.Series:
    return d[arm_mask & (d["region"] == region)].set_index("patient")["dice"]


def build_summary(checkpoint_dir: Path, regions) -> pd.DataFrame:
    checkpoint_dir = Path(checkpoint_dir)
    sources = {"T1CE": checkpoint_dir / "segsynth13_per_patient.csv"}  # notebook 13, replaced once notebook 14 has T1CE
    for p in checkpoint_dir.glob("segsynth14_*_per_patient.csv"):
        sources[p.name[len("segsynth14_"):-len("_per_patient.csv")].upper()] = p
    rows = []
    for target, path in sorted(sources.items()):
        if not path.exists():
            continue
        d = load_target(path)
        arm = d["arm"]
        for region in regions:
            r = _arm_dice(d, arm.str.startswith("R real"), region)
            m = _arm_dice(d, arm.str.startswith("M no"), region)
            row = {"missing": target, "region": region, "R": r.mean(), "M": m.mean(), "gap R-M": (r - m.reindex(r.index)).mean()}
            for g in GENERATORS:
                s = _arm_dice(d, arm == f"S {g}", region)
                row[f"S {g} - M"] = (s - m.reindex(s.index)).mean() if len(s) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)
