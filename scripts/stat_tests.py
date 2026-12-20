"""Paired Wilcoxon signed-rank tests used in the thesis (same test patients, per-patient Dice).

Writes
  checkpoints/stats_baselines.csv          model A vs model B, per region
  checkpoints/stats_missing_modality.csv   S (each generator) minus M, per missing modality and region
Columns: mean_diff = mean(A - B) over patients, n = patients with the region in the ground truth,
p_wilcoxon (two-sided, no multiple-comparison correction), significant = p < 0.01.
Only patients whose region is present in the ground truth are used (the "present" aggregation of
docs/evaluation_protocol.md); in the missing-modality experiment the two seeds are averaged per patient first.
Run:  python scripts/stat_tests.py
"""
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

CK = Path(__file__).resolve().parents[1] / "checkpoints"
REGIONS = ["WT", "TC", "ET", "RC"]
ALPHA = 0.01


def paired(a: pd.Series, b: pd.Series) -> dict:
    d = (a - b).dropna()
    p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
    return dict(mean_diff=d.mean(), median_diff=d.median(), n=len(d), p_wilcoxon=p, significant=p < ALPHA)


def baselines() -> pd.DataFrame:
    d = pd.read_csv(CK / "baselines_per_patient.csv")
    d = d[d.gt_present]
    pairs = [("Attention U-Net", "2D U-Net"), ("3D U-Net", "2D U-Net"), ("nnU-Net 2D", "2D U-Net"),
             ("nnU-Net 2D", "Attention U-Net"), ("nnU-Net 2D", "3D U-Net"), ("3D U-Net", "Attention U-Net")]
    rows = []
    for a, b in pairs:
        for r in REGIONS:
            x = d[(d.arm == a) & (d.region == r)].set_index("patient").dice
            y = d[(d.arm == b) & (d.region == r)].set_index("patient").dice
            rows.append(dict(model_a=a, model_b=b, region=r, **paired(x, y)))
    return pd.DataFrame(rows)


def missing_modality() -> pd.DataFrame:
    rows = []
    for mod in ["T1CE", "T1", "T2", "FLAIR"]:
        d = pd.read_csv(CK / f"segsynth14_{mod.lower()}_per_patient.csv")
        d = d[(d.kind == "own") & d.gt_present]
        pp = d.groupby(["arm", "region", "patient"]).dice.mean().reset_index()   # average over seeds
        arms = pp.arm.unique()
        m = next(a for a in arms if a.startswith("M "))
        for s in [a for a in arms if a.startswith("S ")]:
            for r in REGIONS:
                x = pp[(pp.arm == s) & (pp.region == r)].set_index("patient").dice
                y = pp[(pp.arm == m) & (pp.region == r)].set_index("patient").dice
                rows.append(dict(missing=mod, variant_a=s, variant_b=m, region=r, **paired(x, y)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    b, mm = baselines(), missing_modality()
    b.to_csv(CK / "stats_baselines.csv", index=False)
    mm.to_csv(CK / "stats_missing_modality.csv", index=False)
    print(b.round(4).to_string(index=False))
    print(mm.round(4).to_string(index=False))
