"""Datasets in which the real T1CE channel is replaced by a synthetic one (or dropped / zeroed).

The synthetic channel is computed once per generator and cached next to the volumes:
    <cache_dir>/<generator>/<split>/<patient>.npy    float16 (Z, H, W)   synthetic T1CE, zero on slices that were not computed

Input modes of a segmenter (channel order of the volumes is T1, T1CE, T2, FLAIR); `target` is the missing modality (default T1CE):
    real     the 4 real channels
    synth    target replaced by the cached synthetic image           (4 channels)
    zero     target set to 0                                          (4 channels)
    copy     target replaced by channel `copy_from` (default T1; "copy_t1" is an alias)   (4 channels)
    drop     target removed, the model sees the 3 other modalities    (3 channels)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from brain_mri.data.synthetic_slices import SliceSource

T1, T1CE, T2, FLAIR = 0, 1, 2, 3
SYNTH_INPUT_IDX = [T1, T2, FLAIR]          # inputs of the generators of the T1CE target (kept for compatibility)
MODES = ("real", "synth", "zero", "copy", "copy_t1", "drop")
MODALITY_INDEX = {"T1": T1, "T1CE": T1CE, "T2": T2, "FLAIR": FLAIR}


def target_index(target) -> int:
    return MODALITY_INDEX[target.upper()] if isinstance(target, str) else int(target)


def input_idx(target) -> list[int]:
    """The 3 channels that remain when `target` is missing (generator input, input of the 3-channel segmenter)."""
    t = target_index(target)
    return [i for i in range(4) if i != t]


def n_channels(mode: str) -> int:
    return 3 if mode == "drop" else 4


def apply_mode(image: torch.Tensor, mode: str, synth: torch.Tensor | None = None, target=T1CE, copy_from=T1) -> torch.Tensor:
    """image (4, ...) float32 -> model input; `synth` has the shape of `image[target]` (used by mode 'synth')."""
    t = target_index(target)
    if mode == "real":
        return image
    if mode == "drop":
        return image[input_idx(t)]
    image = image.clone()
    if mode == "zero":
        image[t] = 0
    elif mode in ("copy", "copy_t1"):
        image[t] = image[target_index(copy_from) if mode == "copy" else T1]
    elif mode == "synth":
        image[t] = synth
    else:
        raise ValueError(mode)
    return image


def synth_path(cache_dir: Path | str, generator: str, split: str, pid: str) -> Path:
    return Path(cache_dir) / generator / split / f"{pid}.npy"


# ----------------------------------------------------------------------------------------------------------------
# cache
# ----------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def build_synth_cache(predict: Callable, volume_dir: Path | str, out_dir: Path | str, z_by_patient: dict[str, np.ndarray],
                      device, batch_size: int = 32, desc: str = "", target=T1CE) -> None:
    """Runs a generator over the chosen slices of every scan and stores the synthetic `target` modality. Resumable (existing files are kept).

    `predict(inputs (B,3,H,W), brain (B,1,H,W)) -> (B,1,H,W)` is the same interface as in `synthesis_eval`.
    `z_by_patient` maps a patient id to the slice indices to synthesise (other slices stay zero in the file)."""
    volume_dir, out_dir = Path(volume_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    in_idx = input_idx(target)
    for pid, zs in tqdm(z_by_patient.items(), desc=desc, unit="scan"):
        target = out_dir / f"{pid}.npy"
        if target.exists():
            continue
        image = np.load(volume_dir / f"{pid}_image.npy", mmap_mode="r")
        out = np.zeros(image.shape[1:], dtype=np.float16)
        zs = np.sort(np.asarray(zs))
        for i in range(0, len(zs), batch_size):
            zb = zs[i:i + batch_size]
            inputs = torch.from_numpy(np.stack([np.array(image[in_idx, int(z)]) for z in zb])).to(device)
            brain = (inputs != 0).any(dim=1, keepdim=True).float()
            out[zb] = predict(inputs, brain)[:, 0].float().cpu().numpy().astype(np.float16)
        tmp = target.with_name(target.name + ".tmp")
        with open(tmp, "wb") as f:
            np.save(f, out)
        os.replace(tmp, target)


# ----------------------------------------------------------------------------------------------------------------
# training / validation slices
# ----------------------------------------------------------------------------------------------------------------
class ReplacedSliceDataset(Dataset):
    """(model input, mask) for the given index rows (columns `patient`, `z`) with the `target` channel treated according to `mode`."""

    def __init__(self, volume_dir: Path | str, rows: pd.DataFrame, mode: str, cache_dir: Path | str | None = None,
                 generator: str | None = None, split: str | None = None, target=T1CE, copy_from=T1):
        if mode == "synth" and not (cache_dir and generator and split):
            raise ValueError("mode 'synth' needs cache_dir, generator and split")
        self.src = SliceSource(volume_dir)
        self.patients, self.z = rows["patient"].to_numpy(), rows["z"].to_numpy()
        self.mode, self.cache_dir, self.generator, self.split = mode, cache_dir, generator, split
        self.target, self.copy_from = target_index(target), target_index(copy_from)
        self._synth: dict[str, np.ndarray] = {}

    def __getstate__(self):                                 # never pickle open memmaps into DataLoader workers
        state = dict(self.__dict__)
        state["_synth"] = {}
        return state

    def __len__(self) -> int:
        return len(self.patients)

    def _synth_slice(self, pid: str, z: int) -> torch.Tensor:
        if pid not in self._synth:
            if len(self._synth) > 200:
                self._synth.clear()
            self._synth[pid] = np.load(synth_path(self.cache_dir, self.generator, self.split, pid), mmap_mode="r")
        return torch.from_numpy(np.array(self._synth[pid][z], dtype=np.float32))

    def __getitem__(self, idx: int):
        pid, z = self.patients[idx], int(self.z[idx])
        image, mask = self.src.get(pid, z)
        image = torch.from_numpy(image)
        synth = self._synth_slice(pid, z) if self.mode == "synth" else None
        return apply_mode(image, self.mode, synth, self.target, self.copy_from), torch.from_numpy(mask.astype(np.int64))


def replace_volume(image: torch.Tensor, mode: str, cache_dir: Path | str | None = None, generator: str | None = None,
                   split: str | None = None, pid: str | None = None, target=T1CE, copy_from=T1) -> torch.Tensor:
    """Whole volume (4, Z, H, W) -> model input (3 or 4, Z, H, W), used for the test evaluation."""
    synth = None
    if mode == "synth":
        synth = torch.from_numpy(np.load(synth_path(cache_dir, generator, split, pid)).astype(np.float32))
    return apply_mode(image, mode, synth, target, copy_from)
