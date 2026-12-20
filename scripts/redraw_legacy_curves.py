"""Redraw five legacy learning-curve PNGs in the SciencePlots style.

The training histories of the 2D U-Net, Attention U-Net, leaky U-Net and of the
T1CE generator / pix2pix runs were never saved to disk (only the PNGs exist).
Retraining would overwrite the checkpoints used for all reported results, so the
curves are *digitised from the original PNGs*: every panel is calibrated from its
grid lines / tick labels, and the value at each integer epoch is read from the
curve pixels.  The result is written to ``checkpoints/<name>_digitized.csv`` and
the figure is redrawn in the common style.  Accuracy is ~0.5 px (< 0.001 in
Dice/SSIM, checked against ``best_dice`` / ``best_ssim`` stored in the checkpoints).

    python scripts/redraw_legacy_curves.py [--check]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from brain_mri.plotting import use_science_style  # noqa: E402

CK = ROOT / "checkpoints"
SRC = CK / "_legacy_png"          # untouched copies of the original PNGs

BLUE, ORANGE, GREEN, RED, TGREEN = (31, 119, 180), (255, 127, 14), (0, 128, 0), (214, 39, 40), (44, 160, 44)
N_EPOCHS = 30
START_LOW = {"val_dice", "d_loss"}   # series whose first point must not be taken from the legend handle

# y tick values (bottom -> top gridline) per panel, read from the original figures
SPECS = {
    "learning_curves": dict(
        panels=[
            dict(yticks=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
                 series=[("train_loss", BLUE), ("val_loss", ORANGE)]),
            dict(yticks=[0.78, 0.79, 0.80, 0.81, 0.82, 0.83], series=[("val_dice", GREEN)]),
        ], ckpt="best_unet", key="best_dice"),
    "learning_curves_attention": dict(
        panels=[
            dict(yticks=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
                 series=[("train_loss", BLUE), ("val_loss", ORANGE)]),
            dict(yticks=[0.800, 0.805, 0.810, 0.815, 0.820, 0.825, 0.830, 0.835, 0.840],
                 series=[("val_dice", GREEN)]),
        ], ckpt="best_attention_unet", key="best_dice"),
    "learning_curves_leaky": dict(
        panels=[
            dict(yticks=[0.2, 0.4, 0.6, 0.8, 1.0], series=[("train_loss", BLUE), ("val_loss", ORANGE)]),
            dict(yticks=[0.74, 0.76, 0.78, 0.80, 0.82], series=[("val_dice", GREEN)]),
        ], ckpt="best_unet_leaky", key="best_dice"),
    "learning_curves_generator_t1ce": dict(
        panels=[
            dict(yticks=[0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75],
                 series=[("train_loss", BLUE), ("val_loss", ORANGE)]),
            dict(yticks=[0.575, 0.580, 0.585, 0.590, 0.595, 0.600, 0.605], series=[("val_ssim", GREEN)]),
        ], ckpt="best_generator_t1ce", key="best_ssim"),
    "learning_curves_pix2pix_t1ce": dict(
        panels=[
            dict(yticks=[0.5, 1.0, 1.5, 2.0, 2.5],
                 series=[("g_recon_train", BLUE), ("g_recon_val", ORANGE), ("g_adv_train", TGREEN)]),
            dict(yticks=[0.32, 0.34, 0.36, 0.38, 0.40], series=[("d_loss", RED)]),
            dict(yticks=[0.565, 0.570, 0.575, 0.580, 0.585, 0.590], series=[("val_ssim", GREEN)]),
        ], ckpt="best_pix2pix_generator_t1ce", key="best_ssim"),
}


# ----------------------------------------------------------------------------- digitising
def _runs(mask1d):
    idx = np.flatnonzero(mask1d)
    if idx.size == 0:
        return []
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    return [(g[0], g[-1]) for g in np.split(idx, splits)]


def find_frames(rgb):
    """Return list of (x0, x1, y0, y1) for the black axes frames."""
    dark = (rgb.sum(axis=2) < 300)
    h, w = dark.shape
    cols = np.flatnonzero(dark.sum(axis=0) > 0.5 * h)
    xs = [(g[0] + g[-1]) / 2 for g in np.split(cols, np.flatnonzero(np.diff(cols) > 3) + 1)]
    rows = np.flatnonzero(dark.sum(axis=1) > 0.2 * w)
    ys = [(g[0] + g[-1]) / 2 for g in np.split(rows, np.flatnonzero(np.diff(rows) > 3) + 1)]
    y0, y1 = int(round(min(ys))), int(round(max(ys)))
    frames = []
    for a, b in zip(xs[0::2], xs[1::2]):
        frames.append((int(round(a)), int(round(b)), y0, y1))
    return frames


def grid_positions(rgb, frame):
    x0, x1, y0, y1 = frame
    sub = rgb[y0 + 3:y1 - 2, x0 + 3:x1 - 2].astype(int)
    gray = (np.abs(sub - 189).max(axis=2) < 10)
    vx = [(a + b) / 2 + x0 + 3 for a, b in _runs(gray.mean(axis=0) > 0.45)]
    hy = [(a + b) / 2 + y0 + 3 for a, b in _runs(gray.mean(axis=1) > 0.45)]
    return vx, hy


def color_mask(rgb, color, tol=40):
    return np.abs(rgb.astype(int) - np.array(color)).max(axis=2) < tol


def series_name_low(name):
    return name in START_LOW


def drop_legend_handles(rgb, m):
    """Remove legend line samples: short horizontal strokes with legend text right next to them."""
    from scipy import ndimage as ndi
    dark = rgb.sum(axis=2) < 250
    lab, n = ndi.label(m)
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        ys, xs = sl
        w, h = xs.stop - xs.start, ys.stop - ys.start
        if 25 <= w <= 90 and h <= 10 and dark[ys.start - 2:ys.stop + 2, xs.stop + 5:xs.stop + 40].sum() > 15:
            m[lab == i] = False
    return m


def digitise_panel(rgb, frame, yticks, series):
    vx, hy = grid_positions(rgb, frame)
    if len(hy) != len(yticks):
        raise RuntimeError(f"expected {len(yticks)} horizontal grid lines, found {len(hy)}: {hy}")
    # x calibration from vertical grid lines at epochs 0,5,...,30
    ex = np.arange(0, 5 * len(vx), 5)
    ax, bx = np.polyfit(ex, vx, 1)
    ay, by = np.polyfit(hy, yticks[::-1], 1)             # value = ay * pixel + by
    x0, x1, y0, y1 = frame
    out = {}
    for name, color in series:
        m = color_mask(rgb, color)
        m[:y0 + 2] = False; m[y1 - 1:] = False; m[:, :x0 + 2] = False; m[:, x1 - 1:] = False
        m = drop_legend_handles(rgb, m)
        ctr = np.full(N_EPOCHS, np.nan); top = ctr.copy(); bot = ctr.copy()
        prev = None
        for e in range(N_EPOCHS):
            xc = int(round(ax * e + bx))
            runs = _runs(m[:, xc - 1:xc + 2].any(axis=1))
            if not runs:
                continue
            centres = [(r0 + r1) / 2 for r0, r1 in runs]
            if prev is None:
                # legend handles share the curve colour: start from the lowest stroke
                # (every legacy curve starts in the lower half of its panel, legends sit on top)
                pick = int(np.argmax(centres)) if series_name_low(name) else \
                    int(np.argmin([abs(c - np.mean(centres)) for c in centres]))
            else:
                pick = int(np.argmin([abs(c - prev) for c in centres]))
            ctr[e] = centres[pick]; top[e], bot[e] = runs[pick]
            prev = ctr[e]
        # stroke half-width from the flattest parts; at local extrema the vertex is the
        # stroke tip minus half a stroke width, elsewhere the centre of the run
        hw = np.nanpercentile(bot - top, 20) / 2          # half stroke width = the thinnest runs (flat parts)
        px = ctr.copy()
        for e in range(1, N_EPOCHS - 1):
            if np.isnan(ctr[e - 1:e + 2]).any():
                continue
            if ctr[e] < ctr[e - 1] and ctr[e] < ctr[e + 1] and (bot[e] - top[e]) > 2 * hw + 1:
                px[e] = top[e] + hw          # peak (smaller pixel row = higher value)
            elif ctr[e] > ctr[e - 1] and ctr[e] > ctr[e + 1] and (bot[e] - top[e]) > 2 * hw + 1:
                px[e] = bot[e] - hw          # valley
        # end points: the stroke continues towards the neighbour only, so the vertex is at the opposite edge
        for e, nb in ((0, 1), (N_EPOCHS - 1, N_EPOCHS - 2)):
            if np.isnan(ctr[e]) or np.isnan(ctr[nb]) or (bot[e] - top[e]) <= 2 * hw + 1:
                continue
            px[e] = top[e] + hw if ctr[nb] > ctr[e] else bot[e] - hw
        vals = ay * px + by
        # interpolate epochs hidden behind another curve
        s = pd.Series(vals).interpolate(limit_direction="both")
        out[name] = s.to_numpy()
    return out


def digitise(name):
    spec = SPECS[name]
    rgb = np.array(Image.open(SRC / f"{name}.png").convert("RGB"))
    frames = find_frames(rgb)
    if len(frames) != len(spec["panels"]):
        raise RuntimeError(f"{name}: found {len(frames)} frames, expected {len(spec['panels'])}")
    data = {}
    for frame, p in zip(frames, spec["panels"]):
        data.update(digitise_panel(rgb, frame, p["yticks"], p["series"]))
    df = pd.DataFrame(data)
    df.insert(0, "epoch", np.arange(N_EPOCHS))
    return df


# ----------------------------------------------------------------------------- drawing
def _note(ax, best, value):
    """Label the best epoch at the bottom of the panel (never collides with the curve)."""
    left = best > 15
    ax.text(best - 0.6 if left else best + 0.6, 0.03, f"best {value:.3f} (ep. {best})",
            transform=ax.get_xaxis_transform(), ha="right" if left else "left", fontsize=7)


def draw(name, df, best_value):
    use_science_style()
    ep = df["epoch"] + 1
    if name == "learning_curves_pix2pix_t1ce":
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
        axs[0].plot(ep, df.g_recon_train, label="G recon (L1 + 1-SSIM), train")
        axs[0].plot(ep, df.g_recon_val, label="G recon, val")
        axs[0].plot(ep, df.g_adv_train, label="G adversarial, train")
        axs[0].set(title="Generator loss components", ylabel="Loss")
        axs[1].plot(ep, df.d_loss, color="C3", label="D loss")
        axs[1].set(title="Discriminator loss", ylabel="Loss")
        axs[2].plot(ep, df.val_ssim, color="C2", label="Val SSIM")
        axs[2].set(title="Validation SSIM (brain mask)", ylabel="SSIM")
        best = int(df.val_ssim.idxmax()) + 1
        axs[2].axvline(best, ls=":", color="gray", lw=0.8)
        _note(axs[2], best, best_value)
    else:
        right_col = "val_ssim" if "val_ssim" in df else "val_dice"
        label = "SSIM" if right_col == "val_ssim" else "Dice"
        fig, axs = plt.subplots(1, 2, figsize=(8, 3.4))
        axs[0].plot(ep, df.train_loss, label="Train loss")
        axs[0].plot(ep, df.val_loss, label="Val loss")
        axs[0].set(title="Loss during training", ylabel="Loss")
        axs[1].plot(ep, df[right_col], color="C2", label=f"Val mean {label}")
        ttl = "Validation SSIM (brain mask)" if label == "SSIM" else "Validation mean Dice"
        axs[1].set(title=ttl, ylabel=label)
        best = int(df[right_col].idxmax()) + 1
        axs[1].axvline(best, ls=":", color="gray", lw=0.8)
        _note(axs[1], best, best_value)
    for a in axs:
        a.set_xlabel("Epoch")
        a.legend(loc="best", fontsize=7)
    fig.tight_layout()
    fig.savefig(CK / f"{name}.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only compare with checkpoint best values")
    args = ap.parse_args()
    import torch

    SRC.mkdir(exist_ok=True)
    for name, spec in SPECS.items():
        src = SRC / f"{name}.png"
        if not src.exists():                     # keep the original on first run
            Image.open(CK / f"{name}.png").save(src)
        df = digitise(name)
        col = "val_ssim" if "val_ssim" in df else "val_dice"
        ck = torch.load(CK / f"{spec['ckpt']}.pt", map_location="cpu", weights_only=False)
        print(f"{name:34s} digitised max {col} = {df[col].max():.4f} at epoch {int(df[col].idxmax()) + 1}"
              f" | checkpoint {spec['key']} = {ck[spec['key']]:.4f} (epoch {ck['epoch']})")
        if args.check:
            continue
        df.round(5).to_csv(CK / f"{name}_digitized.csv", index=False)
        draw(name, df, float(ck[spec['key']]))


if __name__ == "__main__":
    main()
