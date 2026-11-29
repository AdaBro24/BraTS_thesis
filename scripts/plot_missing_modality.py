"""Redraw the missing-modality figures (notebook 14) in the SciencePlots style from the saved CSV files.

Reads checkpoints/segsynth14_*_{training_history,per_patient}.csv, segsynth13_* (T1CE, notebook 13)
and segsynth14_summary.csv; writes training_curves, test_dice and summary PNGs straight into
results/05_missing_modality/. The synthetic_examples figures need the models and MRI data, so they are not touched.

Usage: python scripts/plot_missing_modality.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from brain_mri.plotting import use_science_style  # noqa: E402

CKPT = ROOT / "checkpoints"
OUT = ROOT / "results" / "05_missing_modality"
REGIONS = ("WT", "TC", "ET", "RC")
SEG_STEPS_PER_EPOCH = 1000
DPI = 300

RUN_COLORS = {"R": "#3d3d3a", "M": "#9a9a95", "S_unet": "#2a78d6", "S_pix2pix": "#eb6834", "S_resvit": "#1baf7a", "S_diffusion": "#8a4fd6"}
ARM_COLORS = {"S U-Net": "#2a78d6", "S pix2pix": "#eb6834", "S ResViT": "#1baf7a", "S diffusion": "#8a4fd6"}
S_ARMS = list(ARM_COLORS)

# (output folder, file prefix)
TARGETS = [
    ("T1CE", "segsynth14_t1ce"),
    ("T1", "segsynth14_t1"),
    ("T2", "segsynth14_t2"),
    ("FLAIR", "segsynth14_flair"),
    ("T1CE_notebook13", "segsynth13"),
]


def training_curves(prefix: str, folder: str) -> None:
    path = CKPT / f"{prefix}_training_history.csv"
    if not path.exists():
        return
    hist = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for run, h in hist.groupby("run", sort=False):
        arm = run.rsplit("_s", 1)[0]
        axes[0].plot(h["epoch"], h["train_loss"], color=RUN_COLORS[arm], alpha=0.85, lw=1, label=run)
        axes[1].plot(h["epoch"], h["val_mean_dice"], color=RUN_COLORS[arm], alpha=0.85, lw=1, label=run)
    axes[0].set_title("Train loss")
    axes[1].set_title("Validation mean Dice")
    for ax in axes:
        ax.set_xlabel(f"Epoch (= {SEG_STEPS_PER_EPOCH} batches)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylabel("DiceCE loss")
    axes[1].set_ylabel("Mean Dice")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=5.5, frameon=False)
    fig.savefig(OUT / folder / "figures" / f"{prefix}_training_curves.png", dpi=DPI)
    plt.close(fig)


def test_dice(prefix: str, folder: str) -> None:
    path = CKPT / f"{prefix}_per_patient.csv"
    if not path.exists():
        return
    pp = pd.read_csv(path).groupby(["arm", "patient", "region", "gt_present"], as_index=False)["dice"].mean()
    present = pp[pp["gt_present"]]
    arms = list(pp["arm"].unique())
    r_arm = next(a for a in arms if a.startswith("R real"))
    m_arm = next(a for a in arms if a.startswith("M no"))
    s_arms = [a for a in S_ARMS if a in arms]
    bars = [r_arm, m_arm] + s_arms
    colors = {r_arm: RUN_COLORS["R"], m_arm: RUN_COLORS["M"], **ARM_COLORS}
    n_present = present[present["arm"] == r_arm].groupby("region").size()

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3), gridspec_kw={"width_ratios": [3, 2]})
    x = np.arange(len(REGIONS))
    width = 0.8 / len(bars)
    for i, arm in enumerate(bars):
        d = present[present["arm"] == arm]
        axes[0].bar(
            x + (i - (len(bars) - 1) / 2) * width,
            [d[d["region"] == r]["dice"].mean() for r in REGIONS],
            width,
            yerr=[d[d["region"] == r]["dice"].sem() for r in REGIONS],
            capsize=1.5,
            label=arm,
            color=colors[arm],
            error_kw={"lw": 0.6},
        )
    axes[0].set_xticks(x, [f"{r}\n(n={n_present[r]})" for r in REGIONS])
    axes[0].set_ylim(0, 1.3)
    axes[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_ylabel("Dice")
    axes[0].set_title("Test Dice per region (mean $\\pm$ s.e.m.)")
    axes[0].legend(ncol=3, loc="upper center", fontsize=5.5, frameon=False)

    base = present[present["arm"] == m_arm].set_index(["patient", "region"])["dice"]
    for i, arm in enumerate(s_arms):
        cur = present[present["arm"] == arm].set_index(["patient", "region"])["dice"]
        gain = (cur - base).dropna()
        axes[1].bar(
            x + (i - (len(s_arms) - 1) / 2) * 0.2,
            [gain.xs(r, level="region").mean() for r in REGIONS],
            0.2,
            yerr=[gain.xs(r, level="region").sem() for r in REGIONS],
            capsize=1.5,
            label=f"{arm} $-$ M",
            color=colors[arm],
            error_kw={"lw": 0.6},
        )
    axes[1].axhline(0, color="#3d3d3a", lw=0.6)
    axes[1].set_xticks(x, list(REGIONS))
    axes[1].set_ylabel("Dice gain over M")
    axes[1].set_title("Synthetic modality vs. 3-channel model M")
    axes[1].legend(fontsize=5.5)
    fig.tight_layout()
    fig.savefig(OUT / folder / "figures" / f"{prefix}_test_dice.png", dpi=DPI)
    plt.close(fig)


def summary_heatmap() -> None:
    path = CKPT / "segsynth14_summary.csv"
    if not path.exists():
        return
    summary = pd.read_csv(path)
    gain_cols = [c for c in summary.columns if c.endswith("- M")]
    order = [m for m in ("T1", "T1CE", "T2", "FLAIR") if m in set(summary["missing"])]
    gap = summary.pivot(index="missing", columns="region", values="gap R-M").loc[order, list(REGIONS)]
    best = summary.assign(best=summary[gain_cols].max(axis=1)).pivot(index="missing", columns="region", values="best").loc[order, list(REGIONS)]
    fig, axes = plt.subplots(1, 2, figsize=(8, 1.4 + 0.5 * len(order)))
    for ax, tab, title, cmap in [
        (axes[0], gap, "Gap R $-$ M: Dice lost without the modality", "Reds"),
        (axes[1], best, "Best generator $-$ M: Dice won back", "RdBu"),
    ]:
        vmax = max(np.abs(tab.values).max(), 1e-3)
        im = ax.imshow(tab.values, cmap=cmap, vmin=0 if cmap == "Reds" else -vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(REGIONS)), list(REGIONS))
        ax.set_yticks(range(len(tab)), list(tab.index))
        ax.set_title(title, fontsize=7)
        ax.tick_params(which="both", length=0)
        for i in range(tab.shape[0]):
            for j in range(tab.shape[1]):
                v = tab.values[i, j]
                dark = (v > 0.6 * vmax) if cmap == "Reds" else (abs(v) > 0.6 * vmax)
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7, color="white" if dark else "black")
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(OUT / "summary_all_modalities" / "segsynth14_summary.png", dpi=DPI)
    plt.close(fig)


def main() -> None:
    use_science_style()
    for folder, prefix in TARGETS:
        (OUT / folder / "figures").mkdir(parents=True, exist_ok=True)
        training_curves(prefix, folder)
        test_dice(prefix, folder)
        print("done:", folder)
    (OUT / "summary_all_modalities").mkdir(parents=True, exist_ok=True)
    summary_heatmap()
    print("done: summary_all_modalities")


if __name__ == "__main__":
    main()
