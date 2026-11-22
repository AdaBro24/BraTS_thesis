"""3D volumes assembled from the already preprocessed 2D slice tensors.

Building the volumes from `processed_no_leaks/<split>/<patient>/<patient>_zNNN.pt` (instead of
re-reading the NIfTI files) guarantees that the 3D pipeline sees *exactly* the same voxels as the
2D one: same percentile clipping, z-score normalisation, 224x224 crop/pad, z-range and split.

Layout written by `export_volumes_from_slices`:
    <out_root>/<split>/<patient>_image.npy   float32 (4, Z, H, W)   (memory-mappable)
    <out_root>/<split>/<patient>_mask.npy    uint8   (Z, H, W)
    <out_root>/<split>/meta.json             {patient: first z index}
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm


def _atomic_save(path: Path, array: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def export_volumes_from_slices(
    slice_root: Path | str,
    out_root: Path | str,
    splits: tuple[str, ...] = ("train", "validate", "test"),
    overwrite: bool = False,
) -> dict[str, int]:
    """Stacks the per-slice .pt files of every patient into one image/mask volume pair."""
    slice_root, out_root = Path(slice_root), Path(out_root)
    stats = {}
    for split in splits:
        out_dir = out_root / split
        out_dir.mkdir(parents=True, exist_ok=True)
        meta_path = out_dir / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

        patients = sorted(p for p in (slice_root / split).iterdir() if p.is_dir())
        done = 0
        for patient_dir in tqdm(patients, desc=f"Exporting {split}", unit="patient"):
            pid = patient_dir.name
            img_path, msk_path = out_dir / f"{pid}_image.npy", out_dir / f"{pid}_mask.npy"
            if not overwrite and img_path.exists() and msk_path.exists() and pid in meta:
                done += 1
                continue

            files = sorted(patient_dir.glob("*.pt"))
            z_idx = [int(f.stem.rsplit("_z", 1)[1]) for f in files]
            if z_idx != list(range(z_idx[0], z_idx[0] + len(z_idx))):
                raise ValueError(f"{pid}: slices are not contiguous in z")

            items = [torch.load(f, weights_only=True) for f in files]
            image = torch.stack([d["image"] for d in items], dim=1).numpy().astype(np.float32)  # (4, Z, H, W)
            mask = torch.stack([d["mask"] for d in items]).numpy().astype(np.uint8)             # (Z, H, W)

            _atomic_save(img_path, image)
            _atomic_save(msk_path, mask)
            meta[pid] = z_idx[0]
            done += 1
        meta_path.write_text(json.dumps(meta, indent=2))
        stats[split] = done
    return stats


class BratsVolumeDataset(Dataset):
    """Whole volumes for evaluation: returns (image (4,Z,H,W), mask (Z,H,W) long, patient_id)."""

    def __init__(self, split_dir: Path | str):
        self.split_dir = Path(split_dir)
        self.image_files = sorted(self.split_dir.glob("*_image.npy"))
        if not self.image_files:
            raise FileNotFoundError(f"No *_image.npy volumes in {self.split_dir}")

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int):
        img_path = self.image_files[idx]
        pid = img_path.name[: -len("_image.npy")]
        image = torch.from_numpy(np.load(img_path))
        mask = torch.from_numpy(np.load(img_path.with_name(f"{pid}_mask.npy")).astype(np.int64))
        return image, mask, pid


class BratsPatchDataset(Dataset):
    """Random 3D patches (training / validation of the 3D U-Net).

    Every volume yields `samples_per_volume` patches per epoch. With probability `fg_prob` a patch is
    centred (with jitter) on a random tumour voxel, otherwise it is placed uniformly at random, so the
    model also sees plenty of healthy tissue. `deterministic=True` fixes the patches (use for validation).
    No augmentation by default, matching the 2D pipeline; `augment=True` adds random axis flips.
    """

    def __init__(
        self,
        split_dir: Path | str,
        patch_size: tuple[int, int, int] = (96, 96, 96),
        samples_per_volume: int = 4,
        fg_prob: float = 0.5,
        deterministic: bool = False,
        augment: bool = False,
        seed: int = 0,
    ):
        self.split_dir = Path(split_dir)
        self.image_files = sorted(self.split_dir.glob("*_image.npy"))
        if not self.image_files:
            raise FileNotFoundError(f"No *_image.npy volumes in {self.split_dir}")
        self.patch_size = tuple(patch_size)
        self.samples_per_volume = samples_per_volume
        self.fg_prob = fg_prob
        self.deterministic = deterministic
        self.augment = augment
        self.seed = seed
        self._rng: np.random.Generator | None = None  # created lazily, one stream per worker

    def __len__(self) -> int:
        return len(self.image_files) * self.samples_per_volume

    def _get_rng(self, idx: int) -> np.random.Generator:
        if self.deterministic:
            return np.random.default_rng(self.seed + idx)
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed() % 2**32)
        return self._rng

    def _choose_start(self, mask: np.ndarray, rng: np.random.Generator) -> tuple[int, int, int]:
        shape = mask.shape
        if rng.random() < self.fg_prob:
            fg = np.argwhere(mask > 0)
            if len(fg):
                center = fg[rng.integers(len(fg))]
                jitter = [rng.integers(-(p // 4), p // 4 + 1) for p in self.patch_size]
                start = [c - p // 2 + j for c, p, j in zip(center, self.patch_size, jitter)]
                return tuple(int(np.clip(s, 0, max(d - p, 0))) for s, p, d in zip(start, self.patch_size, shape))
        return tuple(int(rng.integers(0, max(d - p, 0) + 1)) for p, d in zip(self.patch_size, shape))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = self._get_rng(idx)
        img_path = self.image_files[idx // self.samples_per_volume]
        pid = img_path.name[: -len("_image.npy")]
        image = np.load(img_path, mmap_mode="r")
        mask = np.load(img_path.with_name(f"{pid}_mask.npy"), mmap_mode="r")

        z, y, x = self._choose_start(mask, rng)
        pz, py, px = self.patch_size
        img_patch = np.array(image[:, z:z + pz, y:y + py, x:x + px])
        msk_patch = np.array(mask[z:z + pz, y:y + py, x:x + px])

        # Volume smaller than the patch along some axis: pad with background (0 / class 0)
        pad = [(0, p - s) for p, s in zip(self.patch_size, msk_patch.shape)]
        if any(after for _, after in pad):
            img_patch = np.pad(img_patch, [(0, 0)] + pad)
            msk_patch = np.pad(msk_patch, pad)

        if self.augment:
            for axis in range(3):
                if rng.random() < 0.5:
                    img_patch = np.flip(img_patch, axis=axis + 1)
                    msk_patch = np.flip(msk_patch, axis=axis)

        return (
            torch.from_numpy(np.ascontiguousarray(img_patch)),
            torch.from_numpy(np.ascontiguousarray(msk_patch).astype(np.int64)),
        )
