"""Diagrams for the thesis: data flow (architektura), dataset classes (dataset_uml), trainer classes (training_uml).

Drawn for an A4 page at \\textwidth (6.3 in wide, text >= 9 pt at print size), SciencePlots style, one column of boxes
per row so nothing has to be shrunk. Output: results/latex_figures/{architektura,dataset_uml,training_uml}.png (300 dpi)
plus .pdf (vector) next to them.

Usage: python scripts/make_diagrams.py        (also run by scripts/make_thesis_figures.py)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from brain_mri.plotting import THESIS_OUT, THESIS_WIDTH, save_thesis, use_thesis_style

FILL = "#e3e3df"   # data stored on disk
EDGE = "#2b2b28"
W = THESIS_WIDTH
LINE = 0.19        # height of one text line in a UML box [in]


def save(fig, name):
    THESIS_OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(THESIS_OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.05)
    save_thesis(fig, f"{name}.png")


def canvas(height):
    """Axes covering the whole figure; 1 data unit = 1 inch."""
    fig = plt.figure(figsize=(W, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, data=False, bold=False):
    """Rounded box with its lower-left corner at (x, y)."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.07", fc=FILL if data else "white", ec=EDGE, lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, p, q, text=None, ls="-", dx=0.06, dy=0.04, ha="left"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.0, color=EDGE, linestyle=ls, shrinkA=0, shrinkB=0))
    if text:
        ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, text, ha=ha, va="center", color="#3d3d3a")


# ---------------------------------------------------------------- data flow
def architecture():
    fig, ax = canvas(8.35)
    lx, lw = 0.05, 2.4      # left column: data path
    rx, rw = 3.4, 2.45      # right column: models
    # left column
    box(ax, lx, 7.45, lw, 0.65, "BraTS-GLI 2024: pliki\nNIfTI (4 sekwencje + maska)", data=True)
    box(ax, lx, 6.05, lw, 1.0, "przetwarzanie wstępne:\npercentyle 1/99, z-score,\nprzekroje $224\\times224$,\npodział pacjentów 70/15/15")
    box(ax, lx, 5.15, lw, 0.55, "przekroje 2D\n(*.pt, obraz + maska)", data=True)
    box(ax, lx, 4.15, lw, 0.6, "objętości\n(*.npy, $4\\times Z\\times224^2$)", data=True)
    arrow(ax, (lx + lw / 2, 7.45), (lx + lw / 2, 7.05))
    arrow(ax, (lx + lw / 2, 6.05), (lx + lw / 2, 5.7))
    arrow(ax, (lx + lw / 2, 5.15), (lx + lw / 2, 4.75), "składanie")
    # right column
    box(ax, rx, 7.35, rw, 0.75, "nnU-Net v2 (2D):\nwłasne przetwarzanie\nwstępne")
    box(ax, rx, 6.4, rw, 0.6, "segmentacja 2D:\nU-Net, Attention U-Net")
    box(ax, rx, 5.35, rw, 0.8, "generatory sekwencji:\nU-Net, pix2pix, ResViT,\ndyfuzja")
    box(ax, rx, 4.55, rw, 0.5, "pamięć podręczna\nobrazów syntetycznych", data=True)
    box(ax, rx, 3.3, rw, 0.95, "eksperyment z brakującą\nsekwencją: segmentatory\nR, M i S (notatnik 14)")
    box(ax, rx, 2.4, rw, 0.6, "U-Net 3D\n(fragmenty $96^3$)")
    arrow(ax, (lx + lw, 7.8), (rx, 7.8), "NIfTI", dx=0.0, dy=0.13, ha="center")
    arrow(ax, (lx + lw, 5.5), (rx, 6.7))
    arrow(ax, (lx + lw, 5.4), (rx, 5.75))
    arrow(ax, (lx + lw, 4.4), (rx, 3.85))
    arrow(ax, (lx + lw, 4.3), (rx, 2.7))
    arrow(ax, (rx + rw / 2, 5.35), (rx + rw / 2, 5.05))
    arrow(ax, (rx + rw / 2, 4.55), (rx + rw / 2, 4.25), "wejście S")
    # evaluation fed by a bus on the right
    box(ax, lx, 0.95, rx + rw - lx, 0.95, "ocena na zbiorze testowym:\nDice i HD95 (WT, TC, ET, RC)\n$\\rightarrow$ tabele CSV i wykresy", data=True)
    bus = rx + rw + 0.3
    for y in (7.72, 6.7, 3.77, 2.7):
        ax.plot([rx + rw, bus], [y, y], color=EDGE, lw=1.0)
    ax.plot([bus, bus], [7.72, 1.42], color=EDGE, lw=1.0)
    arrow(ax, (bus, 1.42), (rx + rw, 1.42))
    # legend
    ax.add_patch(Rectangle((lx, 0.22), 0.3, 0.2, fc=FILL, ec=EDGE, lw=1.0))
    ax.text(lx + 0.4, 0.32, "dane na dysku", va="center")
    ax.add_patch(Rectangle((2.3, 0.22), 0.3, 0.2, fc="white", ec=EDGE, lw=1.0))
    ax.text(2.7, 0.32, "etap przetwarzania", va="center")
    save(fig, "architektura")


# ---------------------------------------------------------------- UML
def uml_class(ax, x, y, w, name, attrs, methods):
    """UML class box with its top-left corner at (x, y); returns its height."""
    h = 0.34 + 0.12 + LINE * (len(attrs) + len(methods)) + 0.08 + 0.1
    ax.add_patch(Rectangle((x, y - h), w, h, fc="white", ec=EDGE, lw=1.0))
    ax.add_patch(Rectangle((x, y - 0.34), w, 0.34, fc=FILL, ec=EDGE, lw=1.0))
    ax.text(x + w / 2, y - 0.17, name, ha="center", va="center", fontweight="bold", fontsize=10)
    yy = y - 0.34 - 0.12
    for a in attrs:
        ax.text(x + 0.08, yy - LINE / 2, a, va="center", family="monospace", fontsize=9)
        yy -= LINE
    ax.plot([x, x + w], [yy - 0.03, yy - 0.03], color=EDGE, lw=0.8)
    yy -= 0.08
    for m in methods:
        ax.text(x + 0.08, yy - LINE / 2, m, va="center", family="monospace", fontsize=9)
        yy -= LINE
    return h


def inherit(ax, child_top, parent_bottom):
    ax.add_patch(FancyArrowPatch(child_top, parent_bottom, arrowstyle="-|>", mutation_scale=16, lw=1.0, color=EDGE, shrinkA=0, shrinkB=0))


def dataset_uml():
    fig, ax = canvas(7.6)
    cw, x1, x2 = 3.05, 0.05, 3.2
    ax.add_patch(Rectangle((x1, 7.1), W - 0.1, 0.4, fc="#f7f7f5", ec=EDGE, lw=1.0, ls="--"))
    ax.text(W / 2, 7.3, "wszystkie klasy dziedziczą po  torch.utils.data.Dataset", ha="center", va="center", style="italic")
    h_b = uml_class(ax, x1, 6.85, cw, "BratsDataset", ["files: list[Path]", "transform"], ["__len__()", "__getitem__(i)", "  -> (obraz, maska)"])
    uml_class(ax, x2, 6.85, cw, "BratsVolumeDataset", ["files: list[Path]"], ["__len__()", "__getitem__(i)", "  -> (obraz, maska) 3D"])
    y2 = 6.85 - h_b - 0.55
    h_s = uml_class(ax, x1, y2, cw, "ModalitySynthesisDataset", ["target_modality"], ["__getitem__(i) ->", "  (wejścia, cel, maska mózgu)"])
    inherit(ax, (x1 + cw / 2, y2), (x1 + cw / 2, 6.85 - h_b))
    ax.text(x1 + cw / 2 + 0.1, y2 + 0.27, "dziedziczy", va="center", color="#3d3d3a")
    h_pt = uml_class(ax, x2, y2, cw, "BratsPatchDataset", ["patch_size = 96^3", "samples_per_volume", "fg_prob = 0.5", "augment, seed"], ["__getitem__(i)", "  -> (fragment, maska)", "_choose_start()"])
    y3 = y2 - max(h_s, h_pt) - 0.45
    h_r = uml_class(ax, x1, y3, cw, "ReplacedSliceDataset", ["mode: real|drop|zero|", "      copy|synth", "target, cache_dir", "generator, split"], ["__getitem__(i)", "__getstate__()"])
    box(ax, x2, y3 - 1.45, cw, 1.45, "create_dataloader(\n  split_dir, batch_size, ...)\n$\\rightarrow$ torch DataLoader\nz BratsDataset lub\nModalitySynthesisDataset")
    ax.text(x1, y3 - h_r - 0.3, "Dane: BratsDataset – przekroje *.pt; BratsVolumeDataset i BratsPatchDataset – objętości *.npy;\nReplacedSliceDataset – objętości *.npy i obrazy syntetyczne z pamięci podręcznej.",
            va="top", fontsize=9, color="#2b2b28")
    save(fig, "dataset_uml")


def training_uml():
    fig, ax = canvas(8.3)
    cw, x1, x2 = 3.05, 0.05, 3.2
    top = 8.2
    h_t = uml_class(ax, x1, top, cw, "Trainer", ["model, criterion, optimizer", "train_loader, val_loader", "scheduler", "spatial_dims = 2 | 3", "checkpoint_dir, name"],
                    ["train_epoch() -> loss", "validate_epoch()", "  -> (loss, Dice)", "fit(epochs) -> history"])
    h_s = uml_class(ax, x2, top, cw, "SynthesisTrainer", ["model (generator), criterion", "train_loader, val_loader", "optimizer, scheduler", "checkpoint_dir, name"],
                    ["_forward(inputs, target,", "         mask)", "train_epoch() -> loss", "validate_epoch()", "  -> (loss, SSIM, PSNR, MAE)", "fit(epochs) -> history"])
    y2 = top - max(h_t, h_s) - 0.6
    h_p = uml_class(ax, x2, y2, cw, "Pix2PixTrainer", ["discriminator", "optimizer_g, optimizer_d", "lambda_recon = 100"], ["_discriminate(inputs, image,", "  mask)", "train_epoch() -> loss", "  (nadpisana)"])
    inherit(ax, (x2 + cw / 2, y2), (x2 + cw / 2, top - h_s))
    ax.text(x2 + cw / 2 + 0.1, y2 + 0.3, "dziedziczy walidację,\nzapis modelu i fit()", va="center", color="#3d3d3a")
    ax.text(x1, top - h_t - 0.25, "Trainer: modele segmentacji (U-Net,\nAttention U-Net, U-Net 3D); punkt\nkontrolny wg średniego Dice na zbiorze\nwalidacyjnym.\n\nSynthesisTrainer: generatory U-Net i\nResViT; punkt kontrolny wg SSIM.",
            va="top", color="#2b2b28")
    y3 = y2 - h_p - 0.55
    h_d = uml_class(ax, x1, y3, cw, "DiffusionTrainer", ["model, ema, diffusion", "lr, ema_decay = 0.999", "warmup_steps, grad_clip", "val_slices, val_steps"],
                    ["train_steps(n) -> loss", "validate() -> SSIM, ...", "fit(epochs, steps_per_epoch)", "_ema_update(), _resume()"])
    ax.text(x2, y3 - 0.05, "DiffusionTrainer: osobna klasa, bo\nuczenie liczone jest w krokach,\nwagi są uśredniane (EMA), a walidacja\npolega na próbkowaniu DDIM.", va="top", color="#2b2b28")
    ax.text(x1, y3 - h_d - 0.25, "Wszystkie klasy: obliczenia w bfloat16, po każdej epoce zapis historii uczenia do pliku CSV.", va="top", color="#3d3d3a")
    save(fig, "training_uml")


def main():
    architecture()
    dataset_uml()
    training_uml()


if __name__ == "__main__":
    use_thesis_style()
    main()
