"""Example axial slice in the four BraTS sequences (T1, T1CE, T2, FLAIR) for the thesis.

Picks the test patient/slice with the largest enhancing tumour (ET, label 3) that also has
oedema (label 2), so every sequence shows something. Writes PNG + PDF into results/thesis_figures/.

Usage: python scripts/make_modalities_figure.py [volume_dir]
"""

import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from brain_mri.plotting import use_science_style  # noqa: E402

VOLUME_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir() else Path(r"D:\brats_volumes_no_leaks")
OUT = ROOT / "results" / "thesis_figures"
NAMES = ["T1", "T1CE", "T2", "FLAIR"]


def best_slice():
    best = (-1, None, None)
    for f in sorted(glob.glob(str(VOLUME_DIR / "test" / "*_mask.npy"))):
        m = np.load(f, mmap_mode="r")
        et = (np.asarray(m) == 3).sum(axis=(1, 2))
        ed = (np.asarray(m) == 2).sum(axis=(1, 2))
        score = np.where(ed > 500, et, 0)
        z = int(score.argmax())
        if score[z] > best[0]:
            best = (int(score[z]), f.replace("_mask.npy", ""), z)
    return best


def main() -> None:
    use_science_style()
    score, stem, z = best_slice()
    img = np.load(stem + "_image.npy", mmap_mode="r")[:, z]
    pid = Path(stem).name
    print(f"patient {pid}, slice z={z}, ET pixels={score}")
    OUT.mkdir(parents=True, exist_ok=True)
    for layout, (rows, cols, size) in {"2x2": (2, 2, (3.4, 3.5)), "row": (1, 4, (7.0, 1.95))}.items():
        fig, axes = plt.subplots(rows, cols, figsize=size)
        for ax, name, ch in zip(np.ravel(axes), NAMES, img):
            ch = np.rot90(ch, k=-1)  # arrays are stored front-left; show the standard view (front up)
            brain = ch != 0
            lo, hi = np.percentile(ch[brain], [1, 99.5])
            ax.imshow(np.where(brain, ch, lo), cmap="gray", vmin=lo, vmax=hi)
            ax.set_title(name, fontsize=8)
            ax.axis("off")
        fig.tight_layout(pad=0.3)
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"modalnosci_{layout}.{ext}", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
