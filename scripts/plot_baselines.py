"""Group 01 (baseline segmenters) in SciencePlots, all from CSV files, one evaluation protocol.

Inputs (checkpoints/): baselines_per_patient.csv (scripts/evaluate_baselines.py), best_unet3d_history.csv and
nnunet_2d_history.csv (scripts/extract_histories.py), pipeline_metrics.csv, pipeline_timing.csv.
Outputs: results/01_segmentation_baselines/figures/*.png and tables/baselines_summary.csv.

Protocol (the same as notebooks 09-14): per-patient region Dice and HD95 on whole test volumes, regions WT/TC/ET/RC
(BraTS 2024), empty-mask convention. "present" = mean over the patients whose ground truth contains the region.

Usage: python scripts/plot_baselines.py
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
OUT = ROOT / "results" / "01_segmentation_baselines"
REGIONS = ("WT", "TC", "ET", "RC")
MODELS = ["2D U-Net", "Attention U-Net", "3D U-Net", "nnU-Net 2D"]
MODEL_COLORS = {"2D U-Net": "#2a78d6", "Attention U-Net": "#1baf7a", "3D U-Net": "#eb6834", "nnU-Net 2D": "#8a4fd6"}
METHOD_COLORS = {"entropy": "#eb6834", "boundary ring": "#2a78d6", "entropy + ring": "#8a4fd6", "random (tumour zone)": "#7a7a75"}
DPI = 300


def save(fig, name: str) -> None:
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / name, dpi=DPI)
    plt.close(fig)
    print("done:", name)


def summary_table(pp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (arm, region), d in pp.groupby(["arm", "region"]):
        p = d[d["gt_present"]]
        rows.append(
            dict(
                model=arm, region=region, n_present=len(p), n_all=len(d),
                dice_present=p["dice"].mean(), dice_present_sem=p["dice"].sem(),
                dice_all=d["dice"].mean(), hd95_present_median=p["hd95"].median(), hd95_all_mean=d["hd95"].mean(),
            )
        )
    t = pd.DataFrame(rows)
    t["model"] = pd.Categorical(t["model"], MODELS, ordered=True)
    t["region"] = pd.Categorical(t["region"], REGIONS, ordered=True)
    return t.sort_values(["model", "region"]).reset_index(drop=True)


def test_dice_and_hd95(pp: pd.DataFrame, models) -> None:
    present = pp[pp["gt_present"]]
    n_present = present[present["arm"] == models[0]].groupby("region").size()
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3))
    x = np.arange(len(REGIONS))
    width = 0.8 / len(models)
    for i, m in enumerate(models):
        d = present[present["arm"] == m]
        pos = x + (i - (len(models) - 1) / 2) * width
        axes[0].bar(pos, [d[d["region"] == r]["dice"].mean() for r in REGIONS], width, yerr=[d[d["region"] == r]["dice"].sem() for r in REGIONS],
                    capsize=1.5, label=m, color=MODEL_COLORS[m], error_kw={"lw": 0.6})
        med = [d[d["region"] == r]["hd95"].median() for r in REGIONS]
        q1 = [d[d["region"] == r]["hd95"].quantile(0.25) for r in REGIONS]
        q3 = [d[d["region"] == r]["hd95"].quantile(0.75) for r in REGIONS]
        axes[1].bar(pos, med, width, yerr=[np.array(med) - q1, np.array(q3) - med], capsize=1.5, color=MODEL_COLORS[m], error_kw={"lw": 0.6})
    for ax in axes:
        ax.set_xticks(x, [f"{r}\n(n={n_present[r]})" for r in REGIONS])
    axes[0].set_ylim(0, 1.3)
    axes[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_ylabel("Dice")
    axes[0].set_title("Test Dice (mean $\\pm$ s.e.m.)")
    axes[0].legend(ncol=2, loc="upper center", fontsize=5.5, frameon=False)
    axes[1].set_ylabel("HD95 [mm]")
    axes[1].set_title("Test HD95 (median, IQR)")
    fig.tight_layout()
    save(fig, "baselines_test_dice.png")


def per_patient_boxplots(pp: pd.DataFrame, models) -> None:
    present = pp[pp["gt_present"]]
    fig, axes = plt.subplots(2, len(REGIONS), figsize=(7.2, 4.6), sharey="row")
    for row, (metric, ylabel) in enumerate([("dice", "Dice"), ("hd95", "HD95 [mm]")]):
        for col, region in enumerate(REGIONS):
            ax = axes[row, col]
            sub = present[present["region"] == region]
            data = [sub[sub["arm"] == m][metric].values for m in models]
            bp = ax.boxplot(data, tick_labels=["2D", "Att.", "3D", "nnU"][: len(models)], patch_artist=True, flierprops=dict(markersize=1.5, alpha=0.5), widths=0.6)
            for patch, m in zip(bp["boxes"], models):
                patch.set_facecolor(MODEL_COLORS[m])
                patch.set_alpha(0.55)
            for med in bp["medians"]:
                med.set_color("#3d3d3a")
            ax.set_title(f"{region} (n={len(data[0])})", fontsize=7)
            ax.tick_params(axis="x", labelsize=6)
            if col == 0:
                ax.set_ylabel(ylabel)
        if metric == "hd95":
            axes[row, 0].set_yscale("log")
    fig.tight_layout()
    save(fig, "baselines_per_patient_dice_hd95.png")


def learning_curves() -> None:
    h3 = pd.read_csv(CKPT / "best_unet3d_history.csv")
    hn = pd.read_csv(CKPT / "nnunet_2d_history.csv")
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.6))
    for ax, h, title in [(axes[0], h3, "3D U-Net (DiceCE)"), (axes[1], hn, "nnU-Net 2D (Dice + CE)")]:
        ax.plot(h["epoch"], h["train_loss"], label="train")
        ax.plot(h["epoch"], h["val_loss"], label="validation")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend(fontsize=5.5)
    axes[2].plot(h3["epoch"], h3["val_mean_dice"], color=MODEL_COLORS["3D U-Net"], label="3D U-Net (patches)")
    axes[2].plot(hn["epoch"], hn["val_mean_dice"], color=MODEL_COLORS["nnU-Net 2D"], label="nnU-Net (pseudo Dice)")
    axes[2].set_title("Validation mean Dice")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Mean Dice")
    axes[2].legend(fontsize=5.5, loc="lower right")
    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    save(fig, "baselines_learning_curves.png")


def pipeline_plots() -> None:
    m = pd.read_csv(CKPT / "pipeline_metrics.csv")
    t = pd.read_csv(CKPT / "pipeline_timing.csv")
    m["budget"], t["budget"] = m["budget"].fillna(-1), t["budget"].fillna(-1)  # baselines have no budget; NaN cannot be a lookup key
    real = m[m["mode"].isin(["real", "baseline"])]
    base = {name: real[real["method"] == name].groupby("region")["dice"].mean() for name in ("2D U-Net", "3D U-Net")}
    meth = real[~real["method"].isin(["2D U-Net", "3D U-Net"])]

    fig, axes = plt.subplots(1, 4, figsize=(8.5, 2.5))
    for ax, region in zip(axes, REGIONS):
        for name, color in METHOD_COLORS.items():
            d = meth[(meth["method"] == name) & (meth["region"] == region)].groupby("budget")["dice"].mean()
            ax.plot(d.index * 100, d.values, marker="o", ms=2.5, lw=1, color=color, label=name)
        ax.axhline(base["3D U-Net"][region], color="#3d3d3a", ls="--", lw=0.7, label="3D U-Net (whole volume)")
        ax.axhline(base["2D U-Net"][region], color="#3d3d3a", ls=":", lw=0.7, label="2D U-Net")
        ax.set_title(region)
        ax.set_xlabel("Re-segmented blocks [%]")
    axes[0].set_ylabel("Dice")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=5.5, frameon=False)
    save(fig, "pipeline_dice_vs_budget.png")

    per_patient_mean = real.groupby(["method", "budget", "patient"], dropna=False)["dice"].mean().groupby(["method", "budget"], dropna=False).mean()
    mean_time = t.groupby(["method", "budget"], dropna=False)["t_total"].mean()
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for name, color in METHOD_COLORS.items():
        idx = [i for i in per_patient_mean.index if i[0] == name]
        ax.plot([mean_time[i] for i in idx], [per_patient_mean[i] for i in idx], marker="o", ms=2.5, lw=1, color=color, label=name)
    for name, marker in (("2D U-Net", "s"), ("3D U-Net", "D")):
        i = next(i for i in per_patient_mean.index if i[0] == name)
        ax.plot(mean_time[i], per_patient_mean[i], marker, color="#3d3d3a", ms=4)
        ax.annotate(name, (mean_time[i], per_patient_mean[i]), textcoords="offset points", xytext=(4, -7), fontsize=6)
    ax.set_xlabel("Mean time per patient [s]")
    ax.set_ylabel("Mean Dice (WT, TC, ET, RC), all patients")
    ax.legend(fontsize=5.5, loc="lower right")
    fig.tight_layout()
    save(fig, "pipeline_dice_vs_time.png")


def main() -> None:
    use_science_style()
    pp = pd.read_csv(CKPT / "baselines_per_patient.csv")
    pp = pp.groupby(["arm", "patient", "region", "gt_present"], as_index=False)[["dice", "hd95"]].mean()
    models = [m for m in MODELS if m in set(pp["arm"])]
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    summary_table(pp).to_csv(OUT / "tables" / "baselines_summary.csv", index=False)
    pp_csv = CKPT / "baselines_per_patient.csv"
    (OUT / "tables" / pp_csv.name).write_bytes(pp_csv.read_bytes())
    for name in ("best_unet3d_history.csv", "nnunet_2d_history.csv"):
        (OUT / "tables" / name).write_bytes((CKPT / name).read_bytes())
    test_dice_and_hd95(pp, models)
    per_patient_boxplots(pp, models)
    learning_curves()
    pipeline_plots()


if __name__ == "__main__":
    main()
