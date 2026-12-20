"""Recover training histories that were never saved as tables.

- 3D U-Net: the epoch lines printed by Trainer.fit are still stored in the outputs of notebooks/08_unet3d.ipynb.
- nnU-Net 2d: parsed from the nnU-Net training log (same file and rules as notebook 03).
Writes checkpoints/best_unet3d_history.csv, nnunet_2d_history.csv (50 epochs) and nnunet_1000ep_history.csv (default 1000-epoch run)
(columns: epoch, train_loss, val_loss, val_mean_dice, lr). New runs write their own CSV (brain_mri.training.history).

Usage: python scripts/extract_histories.py
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints"
NNUNET_RESULTS = Path(r"E:\abronikowski\nnunet\results\Dataset501_BraTSGLI")
NNUNET_FOLD = NNUNET_RESULTS / "nnUNetTrainer_50epochs__nnUNetPlans__2d" / "fold_0"
NNUNET_FOLD_1000 = NNUNET_RESULTS / "nnUNetTrainer__nnUNetPlans__2d" / "fold_0"   # default trainer, 1000 epochs

EPOCH_LINE = re.compile(
    r"Epoch \[(\d+)/\d+\] \| Train Loss: ([\d.]+) \| Val Loss: ([\d.]+) \| Val Mean Dice: ([\d.]+) \| LR: ([\d.e+-]+)"
)


def unet3d() -> None:
    nb = json.loads((ROOT / "notebooks" / "08_unet3d.ipynb").read_text(encoding="utf8"))
    text = ""
    for cell in nb["cells"]:
        if cell["cell_type"] == "code" and "trainer.fit" in "".join(cell["source"]):
            text += "".join("".join(o.get("text", [])) for o in cell.get("outputs", []) if o.get("output_type") == "stream")
    rows = {int(m[1]): dict(epoch=int(m[1]), train_loss=float(m[2]), val_loss=float(m[3]), val_mean_dice=float(m[4]), lr=float(m[5])) for m in EPOCH_LINE.finditer(text)}
    df = pd.DataFrame([rows[k] for k in sorted(rows)])
    df.to_csv(CKPT / "best_unet3d_history.csv", index=False)
    print("best_unet3d_history.csv:", len(df), "epochs")


def nnunet(fold: Path = NNUNET_FOLD, out_name: str = "nnunet_2d_history.csv") -> None:
    logs = sorted(fold.glob("training_log_*.txt"), key=lambda f: f.stat().st_mtime)
    logs = [f for f in logs if "Epoch time" in f.read_text(errors="ignore")]
    text = logs[-1].read_text(errors="ignore")
    series = lambda name: [float(v) for v in re.findall(rf"{name}\s+(-?\d+\.\d+)", text)]  # noqa: E731
    pseudo = re.findall(r"Pseudo dice \[(.*?)\]", text)
    pseudo = np.array([[float(x) for x in re.findall(r"float32\(([-\d.]+|nan)\)", row)] for row in pseudo])
    lr = [float(v) for v in re.findall(r"Current learning rate: ([\d.e+-]+)", text)]
    n = len(series("train_loss"))
    df = pd.DataFrame(
        dict(
            epoch=range(1, n + 1),
            train_loss=series("train_loss"),
            val_loss=series("val_loss"),
            val_mean_dice=np.nanmean(pseudo, axis=1),
            lr=lr[:n] if len(lr) >= n else [np.nan] * n,
        )
    )
    df.to_csv(CKPT / out_name, index=False)
    print(out_name + ":", len(df), "epochs, from", logs[-1].name)


if __name__ == "__main__":
    unet3d()
    nnunet()
    if NNUNET_FOLD_1000.exists():
        nnunet(NNUNET_FOLD_1000, "nnunet_1000ep_history.csv")
