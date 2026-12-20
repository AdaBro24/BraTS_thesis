"""All figures of the thesis, drawn for an A4 page at \\textwidth (16 cm): results/latex_figures/*.png

Rules: 6.3 in wide, panels stacked vertically (or at most 2 columns), fonts >= 9 pt at print size, one shared legend
below the figure, the same colour per model everywhere, Polish labels with units and a decimal comma, PNG 300 dpi.
File names are the ones used by \\includegraphics in the thesis, so the LaTeX source needs no change.

Inputs: CSV files in checkpoints/ (see docs/evaluation_protocol.md); the MRI examples also need the volumes in
D:\\brats_volumes_no_leaks, the synthetic-modality cache in D:\\brats_synth_missing and checkpoints/best_unet.pt.

Usage: python scripts/make_thesis_figures.py [name ...]      (no names = everything; --list shows the names)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from brain_mri.plotting import (  # noqa: E402
    ARM_COLORS, CLASS_COLORS, SEG_COLORS, SEG_MODELS, THESIS_ROW, THESIS_WIDTH, comma, legend_below, save_thesis, use_thesis_style,
)

CK = ROOT / "checkpoints"
VOLUME_DIR = Path(r"D:\brats_volumes_no_leaks")
SYNTH_DIR = Path(r"D:\brats_synth_missing")
REGIONS = ("WT", "TC", "ET", "RC")
W, ROW = THESIS_WIDTH, THESIS_ROW
ARM_NAME = {"2D U-Net": "U-Net 2D", "Attention U-Net": "Attention U-Net", "3D U-Net": "U-Net 3D", "nnU-Net 2D": "nnU-Net 2D"}
S_ARMS = {"S U-Net": "S U-Net", "S pix2pix": "S pix2pix", "S ResViT": "S ResViT", "S diffusion": "S dyfuzja"}
BOX_KW = dict(patch_artist=True, widths=0.17, flierprops=dict(marker="o", markersize=2.2, markerfacecolor="#3d3d3a", markeredgecolor="none", alpha=0.5),
              medianprops=dict(color="#1d1d1b", lw=1.3), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8), boxprops=dict(lw=0.8))
FIGURES = {}


def figure(func):
    FIGURES[func.__name__] = func
    return func


# ------------------------------------------------------------------------------------------ segmentation models
def baselines_present() -> pd.DataFrame:
    pp = pd.read_csv(CK / "baselines_per_patient.csv")
    pp = pp.groupby(["arm", "patient", "region", "gt_present"], as_index=False)[["dice", "hd95"]].mean()
    pp["arm"] = pp["arm"].map(ARM_NAME)
    return pp[pp["gt_present"]]


@figure
def baselines_test_dice() -> None:
    pp = baselines_present()
    n = pp[pp["arm"] == SEG_MODELS[0]].groupby("region").size()
    fig, axes = plt.subplots(2, 1, figsize=(W, 2 * ROW + 0.4), sharex=True)
    x, width = np.arange(len(REGIONS)), 0.2
    for i, m in enumerate(SEG_MODELS):
        g = pp[pp["arm"] == m].groupby("region")
        pos = x + (i - 1.5) * width
        axes[0].bar(pos, g["dice"].mean().reindex(REGIONS), width, yerr=g["dice"].sem().reindex(REGIONS), capsize=2,
                    color=SEG_COLORS[m], label=m, error_kw={"lw": 0.8})
        med, q1, q3 = (g["hd95"].median().reindex(REGIONS), g["hd95"].quantile(0.25).reindex(REGIONS), g["hd95"].quantile(0.75).reindex(REGIONS))
        axes[1].bar(pos, med, width, yerr=[med - q1, q3 - med], capsize=2, color=SEG_COLORS[m], error_kw={"lw": 0.8})
    axes[0].set(ylim=(0, 1), ylabel="Współczynnik Dice'a", title="Dice (średnia ± błąd standardowy)")
    axes[1].set(ylabel="HD95 [mm]", title="HD95 (mediana i rozstęp międzykwartylowy)", xlabel="Region guza")
    axes[1].set_xticks(x, [f"{r}\n(n={n[r]})" for r in REGIONS])
    fig.tight_layout()
    legend_below(fig, ncol=4)
    save_thesis(fig, "baselines_test_dice.png")


@figure
def baselines_per_patient_dice_hd95() -> None:
    pp = baselines_present()
    fig, axes = plt.subplots(2, 1, figsize=(W, 2 * ROW + 0.8), sharex=True)
    x, step = np.arange(len(REGIONS)), 0.2
    for ax, metric in zip(axes, ("dice", "hd95")):
        for i, m in enumerate(SEG_MODELS):
            data = [pp[(pp["arm"] == m) & (pp["region"] == r)][metric].values for r in REGIONS]
            bp = ax.boxplot(data, positions=x + (i - 1.5) * step, **BOX_KW)
            for box in bp["boxes"]:
                box.set(facecolor=SEG_COLORS[m], alpha=0.75)
    axes[0].set(ylim=(-0.03, 1.03), ylabel="Współczynnik Dice'a", title="Dice w poszczególnych badaniach")
    axes[1].set(yscale="log", ylim=(0.6, 500), ylabel="HD95 [mm]", title="HD95 w poszczególnych badaniach (skala logarytmiczna)", xlabel="Region guza")
    axes[1].yaxis.set_minor_formatter(NullFormatter())
    n = pp[pp["arm"] == SEG_MODELS[0]].groupby("region").size()
    axes[1].set_xticks(x, [f"{r}\n(n={n[r]})" for r in REGIONS])
    fig.tight_layout()
    legend_below(fig, [Patch(facecolor=SEG_COLORS[m], alpha=0.75, label=m) for m in SEG_MODELS], SEG_MODELS, ncol=4)
    save_thesis(fig, "baselines_per_patient_dice_hd95.png")


def _histories() -> dict:
    h = {}
    for name, f in (("U-Net 2D", "learning_curves_digitized.csv"), ("Attention U-Net", "learning_curves_attention_digitized.csv")):
        d = pd.read_csv(CK / f)      # digitised from the original figures (histories were never saved), see redraw_legacy_curves.py
        d["epoch"] += 1
        h[name] = d.rename(columns={"val_dice": "val_mean_dice"})
    h["U-Net 3D"] = pd.read_csv(CK / "best_unet3d_history.csv")
    h["nnU-Net 2D"] = pd.read_csv(CK / "nnunet_2d_history.csv")
    return h


@figure
def baselines_learning_curves() -> None:
    h = _histories()
    fig = plt.figure(figsize=(W, 3 * 2.45))
    gs = fig.add_gridspec(3, 2)
    for k, m in enumerate(SEG_MODELS):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        ax.plot(h[m]["epoch"], h[m]["train_loss"], color=SEG_COLORS[m], ls="-")
        ax.plot(h[m]["epoch"], h[m]["val_loss"], color=SEG_COLORS[m], ls="--")
        ax.set(title=m, xlabel="Epoka", ylabel="Strata")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6, steps=[1, 2, 5, 10]))
    ax = fig.add_subplot(gs[2, :])
    for m in SEG_MODELS:
        ax.plot(h[m]["epoch"], h[m]["val_mean_dice"], color=SEG_COLORS[m])
    ax.set(title="Średni Dice na zbiorze walidacyjnym", xlabel="Epoka", ylabel="Średni Dice")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10, steps=[1, 2, 5, 10]))
    fig.tight_layout()
    handles = [Line2D([], [], color="#55554f", ls="-"), Line2D([], [], color="#55554f", ls="--")] + [Line2D([], [], color=SEG_COLORS[m]) for m in SEG_MODELS]
    legend_below(fig, handles, ["zbiór uczący", "zbiór walidacyjny"] + SEG_MODELS, ncol=3)
    save_thesis(fig, "baselines_learning_curves.png")


@figure
def nnunet_1000ep_learning_curves() -> None:
    h = pd.read_csv(CK / "nnunet_1000ep_history.csv")
    c = SEG_COLORS["nnU-Net 2D"]
    fig, axes = plt.subplots(2, 1, figsize=(W, 2 * ROW + 0.2), sharex=True)
    axes[0].plot(h["epoch"], h["train_loss"], color=c, label="zbiór uczący")
    axes[0].plot(h["epoch"], h["val_loss"], color=c, ls="--", lw=1.0, label="zbiór walidacyjny")
    axes[0].set(ylabel="Strata", title="nnU-Net 2D, 1000 epok: strata", ylim=(-0.96, -0.70))
    axes[0].legend(loc="upper right")
    smooth = h["val_mean_dice"].rolling(25, center=True, min_periods=1).mean()
    axes[1].plot(h["epoch"], h["val_mean_dice"], color=c, lw=0.7, alpha=0.4, label="wartość w epoce")
    axes[1].plot(h["epoch"], smooth, color=c, lw=1.8, label="średnia krocząca (25 epok)")
    best = h.loc[h["val_mean_dice"].idxmax()]
    axes[1].set(xlabel="Epoka", ylabel="Pseudo-Dice (średnia z klas)", title="nnU-Net 2D, 1000 epok: pseudo-Dice na zbiorze walidacyjnym", ylim=(0.78, 0.88), xlim=(0, 1000))
    axes[1].legend(loc="lower right")
    axes[1].text(0.015, 0.06, f"maksimum {comma(best['val_mean_dice'], 3)} w epoce {int(best['epoch'])}", transform=axes[1].transAxes)
    fig.tight_layout()
    save_thesis(fig, "nnunet_1000ep_learning_curves.png")


# ------------------------------------------------------------------------------------------ missing sequence
def _arms(pp: pd.DataFrame, target: str):
    arms = list(pp["arm"].unique())
    r = next(a for a in arms if a.startswith("R real"))
    m = next(a for a in arms if a.startswith("M no"))
    names = {r: "R (4 sekwencje)", m: f"M (bez {target})"}
    colors = {names[r]: ARM_COLORS["R"], names[m]: ARM_COLORS["M"]}
    for src, dst in S_ARMS.items():
        if src in arms:
            names[src] = dst
            colors[dst] = ARM_COLORS[dst]
    return r, m, names, colors


def _test_dice(prefix: str, target: str, name: str) -> None:
    pp = pd.read_csv(CK / f"{prefix}_per_patient.csv").groupby(["arm", "patient", "region", "gt_present"], as_index=False)["dice"].mean()
    pp = pp[pp["gt_present"]]
    r_arm, m_arm, names, colors = _arms(pp, target)
    s_arms = [a for a in S_ARMS if a in names]
    n = pp[pp["arm"] == r_arm].groupby("region").size()
    fig, axes = plt.subplots(2, 1, figsize=(W, 2 * ROW + 0.5))
    x = np.arange(len(REGIONS))
    bars = [r_arm, m_arm] + s_arms
    width = 0.8 / len(bars)
    for i, a in enumerate(bars):
        g = pp[pp["arm"] == a].groupby("region")
        axes[0].bar(x + (i - (len(bars) - 1) / 2) * width, g["dice"].mean().reindex(REGIONS), width, yerr=g["dice"].sem().reindex(REGIONS),
                    capsize=1.5, color=colors[names[a]], label=names[a], error_kw={"lw": 0.8})
    axes[0].set(ylim=(0, 1), ylabel="Współczynnik Dice'a", title="Dice (średnia ± błąd standardowy)")
    axes[0].set_xticks(x, [f"{r}\n(n={n[r]})" for r in REGIONS])
    base = pp[pp["arm"] == m_arm].set_index(["patient", "region"])["dice"]
    w2 = 0.2
    for i, a in enumerate(s_arms):
        gain = (pp[pp["arm"] == a].set_index(["patient", "region"])["dice"] - base).dropna()
        axes[1].bar(x + (i - (len(s_arms) - 1) / 2) * w2, [gain.xs(r, level="region").mean() for r in REGIONS], w2,
                    yerr=[gain.xs(r, level="region").sem() for r in REGIONS], capsize=1.5, color=colors[names[a]], error_kw={"lw": 0.8})
    axes[1].axhline(0, color="#3d3d3a", lw=0.8)
    axes[1].set(ylabel="Różnica Dice'a względem M", title="Zmiana Dice'a po użyciu sekwencji syntetycznej (S − M)", xlabel="Region guza")
    axes[1].set_xticks(x, list(REGIONS))
    fig.tight_layout()
    legend_below(fig, ncol=3)
    save_thesis(fig, name)


@figure
def segsynth14_t1ce_test_dice() -> None:
    _test_dice("segsynth14_t1ce", "T1CE", "segsynth14_t1ce_test_dice.png")


@figure
def segsynth14_flair_test_dice() -> None:
    _test_dice("segsynth14_flair", "FLAIR", "segsynth14_flair_test_dice.png")


@figure
def segsynth14_summary() -> None:
    s = pd.read_csv(CK / "segsynth14_summary.csv")
    gain_cols = [c for c in s.columns if c.endswith("- M")]
    order = [m for m in ("T1", "T1CE", "T2", "FLAIR") if m in set(s["missing"])]
    gap = s.pivot(index="missing", columns="region", values="gap R-M").loc[order, list(REGIONS)]
    best = s.assign(best=s[gain_cols].max(axis=1)).pivot(index="missing", columns="region", values="best").loc[order, list(REGIONS)]
    fig, axes = plt.subplots(2, 1, figsize=(W, 2 * 2.5 + 0.3))
    panels = [(axes[0], gap, "Strata Dice'a po usunięciu sekwencji (R − M)", "Reds", "R − M"),
              (axes[1], best, "Zysk Dice'a najlepszego generatora (S − M)", "RdBu", "S − M")]
    for ax, tab, title, cmap, cb_label in panels:
        vmax = max(np.abs(tab.values).max(), 1e-3)
        im = ax.imshow(tab.values, cmap=cmap, vmin=0 if cmap == "Reds" else -vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(REGIONS)), list(REGIONS))
        ax.set_yticks(range(len(tab)), list(tab.index))
        ax.set(title=title, ylabel="Brakująca sekwencja")
        ax.tick_params(which="both", length=0)
        for i in range(tab.shape[0]):
            for j in range(tab.shape[1]):
                v = tab.values[i, j]
                dark = abs(v) > 0.6 * vmax
                ax.text(j, i, comma(v, 2, signed=cmap != "Reds"), ha="center", va="center", color="white" if dark else "black")
        fig.colorbar(im, ax=ax, pad=0.02, fraction=0.045).set_label(cb_label)
    axes[1].set_xlabel("Region guza")
    fig.tight_layout()
    save_thesis(fig, "segsynth14_summary.png")


# ------------------------------------------------------------------------------------------ MRI examples
def _window(ch: np.ndarray, brain: np.ndarray):
    lo, hi = np.percentile(ch[brain], [1, 99.5])
    return lo, hi


def _view(a: np.ndarray) -> np.ndarray:
    return np.rot90(a, k=-1)          # arrays are stored front-left; show the standard view (front up)


def _crop(brain: np.ndarray, margin: int = 6):
    rows, cols = np.where(brain)
    return (slice(max(rows.min() - margin, 0), rows.max() + margin), slice(max(cols.min() - margin, 0), cols.max() + margin))


def _show(ax, ch, brain, box, lo, hi, title=None):
    ax.imshow(np.where(brain, ch, lo)[box], cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
    ax.axis("off")
    if title:
        ax.set_title(title)


def _example_slice():
    from make_modalities_figure import best_slice          # same patient and slice in every MRI figure of the thesis

    _, stem, z = best_slice()
    return stem, z, np.array(np.load(stem + "_image.npy", mmap_mode="r")[:, z]), np.array(np.load(stem + "_mask.npy", mmap_mode="r")[z])


@figure
def modalnosci_row() -> None:
    stem, z, img, _ = _example_slice()
    brain_all = _view((img != 0).any(0))
    box = _crop(brain_all)
    fig, axes = plt.subplots(2, 2, figsize=(5.4, 5.9))
    for ax, name, ch in zip(axes.ravel(), ["T1", "T1CE", "T2", "FLAIR"], img):
        ch, brain = _view(ch), _view(ch != 0)
        _show(ax, ch, brain, box, *_window(ch, brain), title=name)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.01, wspace=0.03, hspace=0.12)
    save_thesis(fig, "modalnosci_row.png")


def _mask_overlay(ax, mask, box):
    ax.imshow(np.ma.masked_where(mask == 0, mask)[box], cmap=ListedColormap(CLASS_COLORS), vmin=1, vmax=4, alpha=0.6, interpolation="nearest")


CLASS_LABELS = ["NETC – rdzeń niewzmacniający się", "SNFH – obrzęk i naciek", "ET – tkanka wzmacniająca się", "RC – jama po resekcji"]


def _segmentation_example(model_name: str = "U-Net 2D"):
    """Typical large-tumour slice: all four classes visible, WT Dice closest to the median of the 30 largest candidates."""
    import torch
    from brain_mri.models.unet import UNet

    cands = []
    for f in sorted((VOLUME_DIR / "test").glob("*_mask.npy")):
        m = np.load(f, mmap_mode="r")
        counts = np.stack([(np.asarray(m) == k).sum(axis=(1, 2)) for k in (1, 2, 3, 4)], axis=1)
        ok = (counts >= 150).all(axis=1)
        if ok.any():
            z = int(np.where(ok, counts.sum(axis=1), 0).argmax())
            cands.append((int(counts[z].sum()), f.name.replace("_mask.npy", ""), z))
    cands = sorted(cands, reverse=True)[:30]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = UNet(in_channels=4, num_classes=5, base_features=64).to(device)
    net.load_state_dict(torch.load(CK / "best_unet.pt", map_location=device, weights_only=True)["model_state_dict"])
    net.eval()
    rows = []
    for _, pid, z in cands:
        img = np.array(np.load(VOLUME_DIR / "test" / f"{pid}_image.npy", mmap_mode="r")[:, z])
        gt = np.array(np.load(VOLUME_DIR / "test" / f"{pid}_mask.npy", mmap_mode="r")[z])
        with torch.no_grad():
            pred = net(torch.from_numpy(img)[None].float().to(device)).argmax(1)[0].cpu().numpy()
        dice = 2 * ((gt > 0) & (pred > 0)).sum() / ((gt > 0).sum() + (pred > 0).sum())
        rows.append((dice, pid, z, img, gt, pred))
    med = np.median([r[0] for r in rows])
    best = min(rows, key=lambda r: abs(r[0] - med))
    print(f"example for segmentation: {best[1]} z={best[2]}, whole-tumour Dice of the slice {best[0]:.3f} (median of candidates {med:.3f})")
    return best


@figure
def przyklad_segmentacji() -> None:
    dice, pid, z, img, gt, pred = _segmentation_example()
    brain = _view((img != 0).any(0))
    box = _crop(brain)
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.7))
    for ax, name, ch in zip(axes.ravel()[:3], ["T1", "T1CE", "T2"], img[:3]):
        ch, b = _view(ch), _view(ch != 0)
        _show(ax, ch, b, box, *_window(ch, b), title=name)
    flair, b = _view(img[3]), _view(img[3] != 0)
    lo, hi = _window(flair, b)
    for ax, title, mask in zip(axes[1], ["FLAIR", "Maska eksperta", "Predykcja U-Net 2D"], [None, gt, pred]):
        _show(ax, flair, b, box, lo, hi, title=title)
        if mask is not None:
            _mask_overlay(ax, _view(mask), box)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.02, wspace=0.03, hspace=0.16)
    legend_below(fig, [Patch(color=c, alpha=0.6) for c in CLASS_COLORS], CLASS_LABELS, ncol=2, gap=0.02)
    save_thesis(fig, "przyklad_segmentacji.png")


@figure
def segsynth14_t1ce_synthetic_examples() -> None:
    from brain_mri.data.replaced_slices import synth_path

    stem, z, img, _ = _example_slice()
    pid = Path(stem).name
    t, ins = 1, [0, 2, 3]                                  # T1CE is channel 1; inputs T1, T2, FLAIR
    brain = _view((img[ins] != 0).any(0))
    box = _crop(brain)
    real = _view(img[t])
    lo, hi = _window(real, brain)                          # one window for the real and all synthetic T1CE images
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.7))
    t1 = _view(img[0])
    _show(axes[0, 0], t1, brain, box, *_window(t1, brain), title="T1 (wejście)")
    _show(axes[0, 1], real, brain, box, lo, hi, title="T1CE rzeczywisty")
    for ax, gen, title in zip([axes[0, 2], axes[1, 0], axes[1, 1], axes[1, 2]], ["unet", "pix2pix", "resvit", "diffusion"], ["U-Net", "pix2pix", "ResViT", "Dyfuzja"]):
        syn = np.array(np.load(synth_path(SYNTH_DIR / "t1ce", gen, "test", pid), mmap_mode="r")[z], dtype=np.float32)
        _show(ax, _view(syn), brain, box, lo, hi, title=f"T1CE – {title}")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01, wspace=0.03, hspace=0.16)
    save_thesis(fig, "segsynth14_t1ce_synthetic_examples.png")


# ------------------------------------------------------------------------------------------ diagrams
@figure
def diagrams() -> None:
    import make_diagrams

    make_diagrams.main()


def main() -> None:
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--list" in sys.argv:
        print("\n".join(FIGURES))
        return
    use_thesis_style()
    for name in names or FIGURES:
        print(f"== {name}")
        FIGURES[name]()


if __name__ == "__main__":
    main()
