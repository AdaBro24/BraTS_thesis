"""Redraw the figures of groups 01, 02 and 04 in the SciencePlots style from the saved CSV files.

Covers every figure whose data is in checkpoints/*.csv:
  01: per_patient_dice_hd95_2d_vs_3d
  02: diffusion11_t1ce_curves, resvit12_t1ce_curves
  04: synth09_gan_curves, synth09_training_curves, synth09_test_dice,
      transplant10_training_curves, transplant10_test_dice
Figures that show MRI slices, 3D volumes or need data that is not saved as a table (learning curves of the
baseline segmenters, uncertainty plots, pipeline plots, ...) have to be redrawn by re-running their notebook.

Usage: python scripts/plot_other_results.py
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
RES = ROOT / "results"
REGIONS = ("WT", "TC", "ET", "RC")
DPI = 300
SEG_STEPS_PER_EPOCH = 1000
ARM_COLORS = {
    "A real": "#9a9a95", "B real+aug": "#2a78d6", "C real+synth": "#eb6834", "D synth only": "#1baf7a",
    "E real+transplant": "#8a4fd6", "F transplant only": "#c2185b",
}
RUN_COLORS = {"A": "#3d3d3a", "B": "#2a78d6", "C": "#eb6834", "D": "#1baf7a", "E": "#8a4fd6", "F": "#c2185b"}


def save(fig, group: str, name: str) -> None:
    out = RES / group / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=DPI)
    plt.close(fig)
    print("done:", group, name)


def per_patient_2d_vs_3d() -> None:
    d = pd.read_csv(CKPT / "per_patient_metrics_2d_vs_3d.csv")
    present = d[d["gt_present"]]
    fig, axes = plt.subplots(2, len(REGIONS), figsize=(7.2, 4.6), sharey="row")
    for row, (metric, ylabel) in enumerate([("dice", "Dice"), ("hd95", "HD95 [mm]")]):
        for col, region in enumerate(REGIONS):
            ax = axes[row, col]
            sub = present[present["region"] == region]
            data = [sub[sub["model"] == m][metric].values for m in ("2D U-Net", "3D U-Net")]
            bp = ax.boxplot(data, tick_labels=["2D", "3D"], patch_artist=True, flierprops=dict(markersize=1.5, alpha=0.5), widths=0.6)
            for patch, color in zip(bp["boxes"], ["#2a78d6", "#eb6834"]):
                patch.set_facecolor(color)
                patch.set_alpha(0.55)
            for med in bp["medians"]:
                med.set_color("#3d3d3a")
            ax.set_title(f"{region} (n={len(data[0])})", fontsize=7)
            if col == 0:
                ax.set_ylabel(ylabel)
        if metric == "hd95":
            axes[row, 0].set_yscale("log")
    fig.tight_layout()
    save(fig, "01_segmentation_baselines", "per_patient_dice_hd95_2d_vs_3d.png")


def diffusion_curves() -> None:
    h = pd.read_csv(CKPT / "diffusion11_t1ce_history.csv")
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.5))
    axes[0].plot(h["epoch"], h["train_loss"], label="train (raw model)")
    axes[0].plot(h["epoch"], h["val_loss"], label="validation (EMA)")
    axes[0].set_title("Velocity MSE (brain)")
    axes[0].legend(fontsize=5.5)
    axes[1].plot(h["epoch"], h["val_ssim"], color="#1baf7a")
    axes[1].set_title("Validation SSIM (DDIM samples)")
    axes[2].plot(h["epoch"], h["val_psnr"], color="#8a4fd6")
    axes[2].set_title("Validation PSNR [dB]")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    save(fig, "02_modality_synthesis_t1ce", "diffusion11_t1ce_curves.png")


def resvit_curves() -> None:
    h = pd.read_csv(CKPT / "resvit12_t1ce_history.csv")
    ep = np.arange(1, len(h) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.5))
    axes[0].plot(ep, h["train_loss_g_recon"], label="G recon (L1 + 1$-$SSIM), train")
    axes[0].plot(ep, h["val_loss"], label="G recon, val")
    axes[0].plot(ep, h["train_loss_g_adv"], label="G adversarial, train")
    axes[0].set_title("Generator loss components")
    axes[0].legend(fontsize=5.5)
    axes[1].plot(ep, h["train_loss_d"], color="#d63c32")
    axes[1].set_title("Discriminator loss")
    axes[2].plot(ep, h["val_ssim"], color="#1baf7a")
    axes[2].set_title("Validation SSIM (brain mask)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    save(fig, "02_modality_synthesis_t1ce", "resvit12_t1ce_curves.png")


def gan_curves() -> None:
    h = pd.read_csv(CKPT / "synth09_gan_history.csv")
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.5))
    axes[0].plot(h["epoch"], h["loss_g_recon"], label="G recon (L1 + 1$-$SSIM), train")
    axes[0].plot(h["epoch"], h["loss_g_adv"], label="G adversarial, train")
    axes[0].set_title("Generator loss components")
    axes[0].legend(fontsize=5.5)
    axes[1].plot(h["epoch"], h["loss_d"], color="#d63c32")
    axes[1].set_title("Discriminator loss")
    axes[2].plot(h["epoch"], h["val_ssim"], color="#1baf7a")
    axes[2].set_title("Validation SSIM (edit region)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    save(fig, "04_rare_classes_and_transplant", "synth09_gan_curves.png")


def training_curves(history_csvs, prefix: str, dotted_first_letters: str = "") -> None:
    hist = pd.concat([pd.read_csv(p) for p in history_csvs])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for run, h in hist.groupby("run", sort=False):
        ls = ":" if run[0] in dotted_first_letters else "-"
        for ax, col in zip(axes, ("train_loss", "val_mean_dice")):
            ax.plot(h["epoch"], h[col], color=RUN_COLORS[run[0]], linestyle=ls, lw=1, alpha=0.9, label=run)
    axes[0].set_title("Train loss" + (" (dotted: notebook 09)" if dotted_first_letters else ""))
    axes[1].set_title("Validation mean Dice")
    axes[0].set_ylabel("DiceCE loss")
    axes[1].set_ylabel("Mean Dice")
    for ax in axes:
        ax.set_xlabel(f"Epoch (= {SEG_STEPS_PER_EPOCH} batches)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    handles, labels = axes[1].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=5.5, frameon=False)
    save(fig, "04_rare_classes_and_transplant", f"{prefix}_training_curves.png")


def test_dice(per_patient: pd.DataFrame, arms, gain_arms, prefix: str) -> None:
    pp = per_patient.groupby(["arm", "patient", "region", "gt_present"], as_index=False)["dice"].mean()
    present = pp[pp["gt_present"]]
    n_present = present[present["arm"] == arms[0]].groupby("region").size()
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3), gridspec_kw={"width_ratios": [3, 2]})
    x = np.arange(len(REGIONS))
    width = 0.8 / len(arms)
    for i, arm in enumerate(arms):
        d = present[present["arm"] == arm]
        axes[0].bar(
            x + (i - (len(arms) - 1) / 2) * width,
            [d[d["region"] == r]["dice"].mean() for r in REGIONS],
            width,
            yerr=[d[d["region"] == r]["dice"].sem() for r in REGIONS],
            capsize=1.5,
            label=arm,
            color=ARM_COLORS[arm],
            error_kw={"lw": 0.6},
        )
    axes[0].set_xticks(x, [f"{r}\n(n={n_present[r]})" for r in REGIONS])
    axes[0].set_ylim(0, 1.3)
    axes[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_ylabel("Dice")
    axes[0].set_title("Test Dice per region (mean $\\pm$ s.e.m.)")
    axes[0].legend(ncol=3, loc="upper center", fontsize=5.5, frameon=False)
    base_arm = "A real"
    base = present[present["arm"] == base_arm].set_index(["patient", "region"])["dice"]
    for i, arm in enumerate(gain_arms):
        cur = present[present["arm"] == arm].set_index(["patient", "region"])["dice"]
        gain = (cur - base).dropna()
        axes[1].bar(
            np.arange(2) + (i - (len(gain_arms) - 1) / 2) * 0.25,
            [gain.xs(r, level="region").mean() for r in ("ET", "RC")],
            0.25,
            yerr=[gain.xs(r, level="region").sem() for r in ("ET", "RC")],
            capsize=1.5,
            label=f"{arm} $-$ A",
            color=ARM_COLORS[arm],
            error_kw={"lw": 0.6},
        )
    axes[1].axhline(0, color="#3d3d3a", lw=0.6)
    axes[1].set_xticks([0, 1], ["ET", "RC"])
    axes[1].set_ylabel("Dice gain over A")
    axes[1].set_title("Rare classes")
    axes[1].legend(fontsize=5.5)
    fig.tight_layout()
    save(fig, "04_rare_classes_and_transplant", f"{prefix}_test_dice.png")


def main() -> None:
    use_science_style()
    per_patient_2d_vs_3d()
    diffusion_curves()
    resvit_curves()
    gan_curves()
    training_curves(sorted(CKPT.glob("synth09_hist_*.csv")), "synth09")
    prev = sorted(CKPT.glob("synth09_hist_*.csv"))
    new = sorted(CKPT.glob("transplant10_hist_*.csv"))
    training_curves(prev + new, "transplant10", dotted_first_letters="ABCD")
    p09 = pd.read_csv(CKPT / "synth09_per_patient.csv")
    test_dice(p09, ["A real", "B real+aug", "C real+synth", "D synth only"], ["B real+aug", "C real+synth"], "synth09")
    p10 = pd.concat([p09, pd.read_csv(CKPT / "transplant10_per_patient.csv")])
    test_dice(
        p10,
        ["A real", "B real+aug", "C real+synth", "D synth only", "E real+transplant", "F transplant only"],
        ["B real+aug", "C real+synth", "E real+transplant"],
        "transplant10",
    )


if __name__ == "__main__":
    main()
