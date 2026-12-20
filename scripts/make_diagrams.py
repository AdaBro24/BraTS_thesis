"""Diagrams for the thesis: data flow (architektura), dataset classes (dataset_uml), trainer classes (training_uml).

Drawn with matplotlib in the SciencePlots style. Output: results/thesis_figures/{architektura,dataset_uml,training_uml}.{png,pdf}
Run: python scripts/make_diagrams.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from brain_mri.plotting import use_science_style

OUT = ROOT / "results" / "thesis_figures"
FILL = "#e3e3df"   # data stored on disk
GREY = "#f7f7f5"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, w, h, text, data=False, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=FILL if data else "white", ec="#2b2b28", lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, p, q, text=None, style="-|>", ls="-", rad=0.0, fs=7.5, dx=0.0, dy=0.12):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11, lw=1.0, color="#2b2b28",
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
    if text:
        ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, text, fontsize=fs, ha="center", va="bottom", color="#55554f")


# ---------------------------------------------------------------- data flow
def architecture():
    fig, ax = plt.subplots(figsize=(11, 6.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 6.6); ax.axis("off")
    # column 1: raw data and preprocessing
    box(ax, 0.1, 5.0, 1.9, 1.0, "BraTS-GLI 2024\npliki NIfTI\n(4 sekwencje + maska)", data=True)
    box(ax, 0.1, 3.4, 1.9, 1.0, "przetwarzanie wstępne\npercentyle 1/99, z-score,\nprzekroje $224\\times224$")
    box(ax, 0.1, 1.9, 1.9, 0.9, "podział pacjentów\n70/15/15\n(data_splits.json)", data=True)
    arrow(ax, (1.05, 5.0), (1.05, 4.4)); arrow(ax, (1.05, 3.4), (1.05, 2.8))
    # column 2: slices and volumes
    box(ax, 2.9, 3.4, 1.9, 1.0, "przekroje 2D\n(*.pt, obraz + maska)", data=True)
    box(ax, 2.9, 1.7, 1.9, 1.0, "objętości\n(*.npy, $4\\times Z\\times224^2$)", data=True)
    arrow(ax, (2.0, 3.9), (2.9, 3.9)); arrow(ax, (3.85, 3.4), (3.85, 2.7), "składanie", dx=0.45, dy=-0.1)
    # column 3: models
    box(ax, 5.8, 5.2, 2.1, 0.9, "segmentacja 2D\nU-Net, Attention U-Net")
    box(ax, 5.8, 3.9, 2.1, 0.9, "generatory (synteza)\nU-Net, pix2pix, ResViT,\ndyfuzja")
    box(ax, 5.8, 2.5, 2.1, 0.9, "U-Net 3D\n(fragmenty $96^3$)")
    box(ax, 5.8, 0.8, 2.1, 1.1, "eksperyment z brakującą\nsekwencją: segmentatory\nR, M i S (notatnik 14)")
    arrow(ax, (4.8, 4.1), (5.8, 5.6)); arrow(ax, (4.8, 3.9), (5.8, 4.35))
    arrow(ax, (4.8, 2.4), (5.8, 2.95)); arrow(ax, (4.8, 2.0), (5.8, 1.5))
    # synth cache
    box(ax, 8.6, 3.9, 2.2, 0.9, "pamięć podręczna\nobrazów syntetycznych\n(*.npy)", data=True)
    arrow(ax, (7.9, 4.35), (8.6, 4.35))
    arrow(ax, (8.7, 3.9), (7.9, 1.75), "wejście S", dx=0.6, dy=0.0)
    # nnU-Net
    box(ax, 2.9, 5.2, 1.9, 0.9, "nnU-Net v2 (2D)\nwłasne przetwarzanie\nwstępne")
    arrow(ax, (2.0, 5.6), (2.9, 5.65), "NIfTI", dy=0.05)
    # outputs
    box(ax, 8.6, 5.3, 2.2, 0.8, "punkty kontrolne\n(wagi *.pt)", data=True)
    arrow(ax, (7.9, 5.65), (8.6, 5.7))
    box(ax, 8.6, 0.3, 2.2, 1.2, "ocena na zbiorze testowym\nDice, HD95 (WT, TC, ET, RC)\n$\\rightarrow$ wyniki: CSV i wykresy", data=True)
    arrow(ax, (7.9, 2.75), (9.2, 1.5)); arrow(ax, (7.9, 1.0), (8.6, 0.95))
    ax.add_patch(Rectangle((0.1, 0.1), 0.35, 0.22, fc=FILL, ec="#2b2b28", lw=1.0)); ax.text(0.55, 0.21, "dane na dysku", fontsize=8, va="center")
    ax.add_patch(Rectangle((2.0, 0.1), 0.35, 0.22, fc="white", ec="#2b2b28", lw=1.0)); ax.text(2.45, 0.21, "etap przetwarzania", fontsize=8, va="center")
    save(fig, "architektura")


# ---------------------------------------------------------------- UML
def uml_class(ax, x, y, w, name, attrs, methods, fs=8):
    """UML class box with top-left corner at (x, y); returns (x, y_bottom, w, h)."""
    line = 0.21
    h = 0.4 + 0.15 + line * (len(attrs) + len(methods)) + 0.1 + 0.14
    ax.add_patch(Rectangle((x, y - h), w, h, fc="white", ec="#2b2b28", lw=1.0))
    ax.add_patch(Rectangle((x, y - 0.4), w, 0.4, fc=FILL, ec="#2b2b28", lw=1.0))
    ax.text(x + w / 2, y - 0.2, name, ha="center", va="center", fontsize=fs + 1, fontweight="bold")
    yy = y - 0.4 - 0.15
    for a in attrs:
        ax.text(x + 0.1, yy - line / 2, a, fontsize=fs, va="center", family="monospace"); yy -= line
    ax.plot([x, x + w], [yy - 0.04, yy - 0.04], color="#2b2b28", lw=0.8); yy -= 0.1
    for m in methods:
        ax.text(x + 0.1, yy - line / 2, m, fontsize=fs, va="center", family="monospace"); yy -= line
    return x, y - h, w, h


def inherit(ax, child_top, parent_bottom):
    ax.add_patch(FancyArrowPatch(child_top, parent_bottom, arrowstyle="-|>", mutation_scale=16, lw=1.0,
                                 color="#2b2b28", fc="white", shrinkA=0, shrinkB=0))


def dataset_uml():
    fig, ax = plt.subplots(figsize=(11, 7.2))
    ax.set_xlim(0, 11); ax.set_ylim(0, 7.2); ax.axis("off")
    ax.add_patch(Rectangle((3.9, 6.5), 3.2, 0.55, fc=GREY, ec="#2b2b28", lw=1.0, ls="--"))
    ax.text(5.5, 6.78, "torch.utils.data.Dataset", ha="center", va="center", fontsize=9, style="italic")
    # layer 1
    b = uml_class(ax, 0.1, 5.6, 2.9, "BratsDataset", ["files: list[Path]", "transform"], ["__len__()", "__getitem__(i) -> (obraz, maska)"])
    s = uml_class(ax, 0.1, 3.3, 2.9, "ModalitySynthesisDataset", ["target_modality"], ["__getitem__(i) ->", "   (wejścia, cel, maska mózgu)"])
    v = uml_class(ax, 3.4, 5.6, 2.3, "BratsVolumeDataset", ["files: list[Path]"], ["__len__()", "__getitem__(i)", "   -> objętość"])
    p = uml_class(ax, 6.0, 5.6, 2.4, "BratsPatchDataset", ["patch_size = 96^3", "samples_per_volume", "fg_prob = 0.5", "augment, seed"],
                  ["__getitem__(i) ->", "   (fragment, maska)", "_choose_start()"])
    r = uml_class(ax, 8.7, 5.6, 2.2, "ReplacedSliceDataset", ["mode: real|drop|zero|", "   copy|synth", "target, cache_dir", "generator, split"],
                  ["__getitem__(i)", "__getstate__()"])
    # inheritance
    inherit(ax, (1.55, 3.3), (1.55, 5.6 - b[3]))
    for x in (4.55, 7.2, 9.8):
        inherit(ax, (x, 5.6), (x, 6.5)) if False else None
    for (x, top) in ((4.55, 5.6), (7.2, 5.6), (9.8, 5.6)):
        ax.add_patch(FancyArrowPatch((x, top), (min(max(x, 4.3), 6.7), 6.5), arrowstyle="-|>", mutation_scale=16, lw=1.0, color="#2b2b28", shrinkA=0, shrinkB=0))
    ax.add_patch(FancyArrowPatch((1.55, 5.6), (4.3, 6.5), arrowstyle="-|>", mutation_scale=16, lw=1.0, color="#2b2b28", shrinkA=0, shrinkB=0))
    box(ax, 3.9, 1.0, 3.6, 0.9, "create_dataloader(split_dir, batch_size, ...)\n$\\rightarrow$ torch DataLoader (dla BratsDataset\ni ModalitySynthesisDataset)", fs=8)
    arrow(ax, (3.0, 2.2), (3.9, 1.7), "tworzy", ls="--", dx=0.1, dy=0.3)
    ax.text(0.15, 1.5, "Dane z dysku:\nBratsDataset: przekroje *.pt\nBratsVolumeDataset, BratsPatchDataset: objętości *.npy\nReplacedSliceDataset: objętości *.npy + obrazy\n   syntetyczne z pamięci podręcznej",
            fontsize=8, va="top", color="#2b2b28") if False else None
    ax.text(7.9, 2.3, "Dane z dysku:\nBratsDataset - przekroje *.pt\nBratsVolumeDataset, BratsPatchDataset -\n   objętości *.npy\nReplacedSliceDataset - objętości *.npy\n   + obrazy syntetyczne (pamięć podręczna)",
            fontsize=8, va="top", color="#2b2b28")
    save(fig, "dataset_uml")


def training_uml():
    fig, ax = plt.subplots(figsize=(11, 6.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 6.6); ax.axis("off")
    t = uml_class(ax, 0.1, 6.3, 3.4, "Trainer", ["model, criterion, optimizer", "train_loader, val_loader", "scheduler", "spatial_dims = 2 | 3", "checkpoint_dir / checkpoint_name"],
                  ["train_epoch() -> loss", "validate_epoch() -> (loss, Dice)", "fit(epochs) -> history"])
    sy = uml_class(ax, 3.9, 6.3, 3.4, "SynthesisTrainer", ["model (generator), criterion", "train_loader, val_loader", "optimizer, scheduler", "checkpoint_dir / checkpoint_name"],
                   ["_forward(inputs, target, mask)", "train_epoch() -> loss", "validate_epoch() -> (loss, SSIM,", "   PSNR, MAE)", "fit(epochs) -> history"])
    d = uml_class(ax, 7.7, 6.3, 3.2, "DiffusionTrainer", ["model, ema, diffusion", "lr, ema_decay = 0.999", "warmup_steps, grad_clip", "val_slices, val_steps"],
                  ["train_steps(n) -> loss", "validate() -> SSIM, ...", "fit(epochs, steps_per_epoch)", "_ema_update(), _resume()"])
    pp = uml_class(ax, 3.9, 2.6, 3.4, "Pix2PixTrainer", ["discriminator", "optimizer_g, optimizer_d", "lambda_recon = 100"],
                   ["_discriminate(inputs, image, mask)", "train_epoch() -> loss  (nadpisana)"])
    inherit(ax, (5.6, 2.6), (5.6, 6.3 - sy[3]))
    ax.text(5.8, 3.35, "dziedziczy walidację,\nzapis modelu i fit()", fontsize=8, color="#55554f", va="center")
    # notes
    ax.text(0.15, 3.6, "Trainer: modele segmentacji (U-Net, Attention U-Net,\nU-Net 3D); punkt kontrolny wg średniego\nwalidacyjnego Dice.", fontsize=8.5, va="top")
    ax.text(0.15, 2.4, "SynthesisTrainer: generatory U-Net i ResViT;\npunkt kontrolny wg walidacyjnego SSIM.", fontsize=8.5, va="top")
    ax.text(7.7, 3.7, "DiffusionTrainer: osobna klasa, bo uczenie\nliczone w krokach, wagi uśredniane (EMA),\nwalidacja przez próbkowanie DDIM.", fontsize=8.5, va="top")
    ax.text(0.15, 1.3, "Wszystkie klasy: obliczenia w bfloat16;\npo każdej epoce zapis historii uczenia\ndo CSV (training/history.py).", fontsize=8.5, va="top", color="#55554f")
    save(fig, "training_uml")


if __name__ == "__main__":
    use_science_style()
    architecture(); dataset_uml(); training_uml()
    print("saved to", OUT)
