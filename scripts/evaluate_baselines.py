"""One evaluation protocol for every baseline segmenter: per-patient BraTS region metrics.

The baseline notebooks (02, 03, 08) report a *global* per-class Dice (voxel counts summed over the whole test set).
The experiments of notebooks 09-14 report the *per-patient region* Dice (WT/TC/ET/RC, BraTS empty-mask convention,
averaged over patients). This script evaluates the baselines with the second protocol, using exactly the code of the
later experiments (brain_mri.models.region_metrics.scan_rows), so that all tables of the thesis are comparable.

Models: 2D U-Net, Attention U-Net, 3D U-Net (checkpoints/*.pt) and nnU-Net 2d (saved predictions).
Output: checkpoints/baselines_per_patient.csv with the same columns as segsynth14_*_per_patient.csv:
    patient, arm, kind, seed, region, gt_present, dice, hd95

Usage: python scripts/evaluate_baselines.py [--no-hd95]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brain_mri.data.volume_dataset import BratsVolumeDataset  # noqa: E402
from brain_mri.models.attention_unet import AttentionUNet  # noqa: E402
from brain_mri.models.region_metrics import scan_rows  # noqa: E402
from brain_mri.models.sliding_window import sliding_window_probs, slicewise_probs_2d  # noqa: E402
from brain_mri.models.unet import UNet  # noqa: E402
from brain_mri.models.unet3d import UNet3D  # noqa: E402

VOLUME_DIR = Path(r"D:\brats_volumes_no_leaks")
NNUNET_BASE = Path(r"E:\abronikowski\nnunet")
NNUNET_PRED = NNUNET_BASE / "predictions" / "test_2d"
NNUNET_LABELS = NNUNET_BASE / "raw" / "Dataset501_BraTSGLI" / "labelsTs"
CKPT = ROOT / "checkpoints"
PATCH = (96, 96, 96)
BASE_FEATURES_3D = 32


def load_model(cls, path: Path, device, **kwargs):
    model = cls(**kwargs).to(device)
    ck = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model


def rows_for(pid: str, arm: str, pred: np.ndarray, gt: np.ndarray, with_hd95: bool) -> list[dict]:
    return [dict(patient=pid, arm=arm, kind="own", seed=0, **r) for r in scan_rows(pred, gt, with_hd95)]


def evaluate_torch_models(with_hd95: bool, device) -> list[dict]:
    models = {
        "2D U-Net": ("2d", load_model(UNet, CKPT / "best_unet.pt", device, in_channels=4, num_classes=5, base_features=64)),
        "Attention U-Net": ("2d", load_model(AttentionUNet, CKPT / "best_attention_unet.pt", device, in_channels=4, num_classes=5, base_features=64)),
        "3D U-Net": ("3d", load_model(UNet3D, CKPT / "best_unet3d.pt", device, in_channels=4, num_classes=5, base_features=BASE_FEATURES_3D)),
    }
    torch.backends.cudnn.benchmark = False
    volumes = BratsVolumeDataset(VOLUME_DIR / "test")
    rows = []
    for i in tqdm(range(len(volumes)), desc="torch models"):
        image, mask, pid = volumes[i]
        gt = mask.numpy()
        for arm, (kind, model) in models.items():
            probs = slicewise_probs_2d(model, image, device=device) if kind == "2d" else sliding_window_probs(model, image, PATCH, 0.5, 4, device)
            rows += rows_for(pid, arm, probs.argmax(0).numpy(), gt, with_hd95)
    return rows


def evaluate_nnunet(with_hd95: bool) -> list[dict]:
    import nibabel as nib

    z_bounds = json.loads((ROOT / "data" / "patients_z_boundaries.json").read_text())
    load = lambda p: np.asanyarray(nib.load(p).dataobj).astype(np.uint8)  # noqa: E731
    rows = []
    for gt_path in tqdm(sorted(NNUNET_LABELS.glob("*.nii.gz")), desc="nnU-Net"):
        case = gt_path.name[: -len(".nii.gz")]
        gt, pr = load(gt_path), load(NNUNET_PRED / gt_path.name)
        if case in z_bounds:  # same z-range as the other models (inclusive, as in get_slice_indices)
            lo, hi = z_bounds[case]
            gt, pr = gt[..., lo : hi + 1], pr[..., lo : hi + 1]
        rows += rows_for(case, "nnU-Net 2D", pr, gt, with_hd95)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-hd95", action="store_true")
    args = parser.parse_args()
    with_hd95 = not args.no_hd95
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    rows = evaluate_torch_models(with_hd95, device) + evaluate_nnunet(with_hd95)
    df = pd.DataFrame(rows, columns=["patient", "arm", "kind", "seed", "region", "gt_present", "dice", "hd95"])
    out = CKPT / "baselines_per_patient.csv"
    df.to_csv(out, index=False)
    present = df[df["gt_present"]]
    print(f"saved {out.name}: {df['patient'].nunique()} patients, {df['arm'].nunique()} models, {time.time() - t0:.0f} s")
    print(present.groupby(["arm", "region"])["dice"].mean().unstack("region").round(3))


if __name__ == "__main__":
    main()
