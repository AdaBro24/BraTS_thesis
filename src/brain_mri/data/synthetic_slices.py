"""Mask-to-image synthesis of extra training slices for the rare BraTS classes (ET = 3, RC = 4).

Everything works on 2D axial slices read from the 3D volumes written by `volume_dataset.export_volumes_from_slices`
(`<volume_dir>/<patient>_image.npy` float32 (4, Z, H, W), `<patient>_mask.npy` uint8 (Z, H, W)).

The label-to-image generator is an *inpainting* generator. Its condition (N_COND channels) is
    [ donor image with the edit region erased (4) | one-hot tumour labels (4) | edit region (1) | brain mask (1) ]
and it fills the edit region with the four modalities that match the label map. Outside the region the donor image is
kept, so the result is a donor brain with a new tumour drawn in. Training is self-supervised on real slices (donor =
the slice itself, label map = its own ground truth), synthesis swaps in a transformed label map of another patient.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm

N_COND = 10          # 4 erased image + 4 one-hot labels + region + brain mask
RARE_MIN_PX = 30     # a slice "contains" a rare class when it has at least this many ET / RC pixels


# ----------------------------------------------------------------------------------------------------------------
# slice index
# ----------------------------------------------------------------------------------------------------------------
def build_slice_index(volume_dir: Path | str, csv_path: Path | str, max_patients: int | None = None) -> pd.DataFrame:
    """One row per slice: patient, z, pixel counts of labels 1-4, tumour pixels and brain pixels (T1 != 0). Cached as csv."""
    csv_path = Path(csv_path)
    if max_patients:
        csv_path = csv_path.with_name(f"{csv_path.stem}_first{max_patients}{csv_path.suffix}")
    if csv_path.exists():
        return pd.read_csv(csv_path)
    files = sorted(Path(volume_dir).glob("*_image.npy"))
    if max_patients:
        files = files[:max_patients]
    rows = []
    for f in tqdm(files, desc=f"Indexing {Path(volume_dir).name}", unit="patient"):
        pid = f.name[: -len("_image.npy")]
        mask = np.load(f.with_name(f"{pid}_mask.npy"), mmap_mode="r")
        z_n = mask.shape[0]
        m = np.asarray(mask).reshape(z_n, -1)
        counts = np.stack([(m == c).sum(1) for c in range(1, 5)], axis=1)
        brain = (np.asarray(np.load(f, mmap_mode="r")[0]).reshape(z_n, -1) != 0).sum(1)
        rows += [(pid, z, *counts[z], brain[z]) for z in range(z_n)]
    df = pd.DataFrame(rows, columns=["patient", "z", "n1", "n2", "n3", "n4", "brain_px"])
    df["tumour_px"] = df[["n1", "n2", "n3", "n4"]].sum(axis=1)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df


def rare_rows(df: pd.DataFrame, min_px: int = RARE_MIN_PX) -> pd.DataFrame:
    return df[(df["n3"] >= min_px) | (df["n4"] >= min_px)]


class SliceSource:
    """Memory-mapped random access to single slices of the volumes."""

    def __init__(self, volume_dir: Path | str):
        self.volume_dir = Path(volume_dir)
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def __getstate__(self):                       # never pickle open memmaps into DataLoader workers
        state = dict(self.__dict__)
        state["_cache"] = {}
        return state

    def get(self, pid: str, z: int) -> tuple[np.ndarray, np.ndarray]:
        if pid not in self._cache:
            if len(self._cache) > 200:
                self._cache.clear()
            self._cache[pid] = (np.load(self.volume_dir / f"{pid}_image.npy", mmap_mode="r"),
                                np.load(self.volume_dir / f"{pid}_mask.npy", mmap_mode="r"))
        image, mask = self._cache[pid]
        return np.array(image[:, z]), np.array(mask[z])


# ----------------------------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------------------------
def _theta(angle: float, scale: float, flip: bool, c_in: torch.Tensor, c_out: torch.Tensor) -> torch.Tensor:
    """Affine map for `grid_sample` (normalised coords, x = width): output point `c_out` samples input point `c_in`,
    with rotation `angle` [rad], magnification `scale` (>1 enlarges) and an optional horizontal flip around it."""
    ca, sa = math.cos(angle), math.sin(angle)
    A = torch.tensor([[ca, -sa], [sa, ca]], dtype=torch.float32) / scale
    if flip:
        A = A @ torch.diag(torch.tensor([-1.0, 1.0]))
    t = c_in - A @ c_out
    return torch.cat([A, t[:, None]], dim=1)


def _warp(x: torch.Tensor, theta: torch.Tensor, mode: str) -> torch.Tensor:
    grid = F.affine_grid(theta[None], (1, *x.shape), align_corners=False)
    return F.grid_sample(x[None], grid, mode=mode, padding_mode="zeros", align_corners=False)[0]


def _norm(xy_pixels: torch.Tensor, size: int) -> torch.Tensor:
    return (xy_pixels + 0.5) / size * 2 - 1


def _centroid(mask: torch.Tensor) -> torch.Tensor:
    ys, xs = torch.nonzero(mask > 0, as_tuple=True)
    return _norm(torch.stack([xs.float().mean(), ys.float().mean()]), mask.shape[-1])


def _dilate(binary: torch.Tensor, k: int) -> torch.Tensor:
    return F.max_pool2d(binary[None], 2 * k + 1, 1, k)[0]


def build_condition(image: torch.Tensor, mask: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """image (4,H,W), mask (H,W) long, region (1,H,W) float -> condition (N_COND,H,W)."""
    brain = (image != 0).any(dim=0, keepdim=True).float()
    onehot = F.one_hot(mask, 5)[..., 1:].permute(2, 0, 1).float()
    return torch.cat([image * (1 - region), onehot, region, brain], dim=0)


# ----------------------------------------------------------------------------------------------------------------
# datasets: segmentation
# ----------------------------------------------------------------------------------------------------------------
class RealSliceDataset(Dataset):
    """Real slices (image (4,H,W) float32, mask (H,W) long) of the given index rows."""

    def __init__(self, volume_dir: Path | str, rows: pd.DataFrame):
        self.src = SliceSource(volume_dir)
        self.patients, self.z = rows["patient"].to_numpy(), rows["z"].to_numpy()

    def __len__(self) -> int:
        return len(self.patients)

    def __getitem__(self, idx: int):
        image, mask = self.src.get(self.patients[idx], int(self.z[idx]))
        return torch.from_numpy(image), torch.from_numpy(mask.astype(np.int64))


class AugmentedRareDataset(Dataset):
    """CONTROL arm: random slices that contain ET / RC, geometrically augmented (rotation, scaling, shift, flip).

    Gives the segmenter the same extra weight on the rare classes and the same geometric variety as the synthetic
    slices, but with real images, so that any gain of the synthetic arm can be attributed to the synthetic *images*."""

    def __init__(self, volume_dir: Path | str, rows: pd.DataFrame, n_samples: int, seed: int = 0):
        self.src = SliceSource(volume_dir)
        self.patients, self.z = rows["patient"].to_numpy(), rows["z"].to_numpy()
        self.n_samples, self.seed = n_samples, seed
        self._rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int):
        if self._rng is None:
            self._rng = np.random.default_rng((torch.initial_seed() + self.seed) % 2**32)
        rng = self._rng
        i = int(rng.integers(len(self.patients)))
        image, mask = self.src.get(self.patients[i], int(self.z[i]))
        image, mask = torch.from_numpy(image), torch.from_numpy(mask.astype(np.float32))[None]
        theta = _theta(math.radians(rng.uniform(-25, 25)), rng.uniform(0.85, 1.2), bool(rng.random() < 0.5),
                       torch.tensor(rng.uniform(-0.12, 0.12, 2), dtype=torch.float32), torch.zeros(2))
        return _warp(image, theta, "bilinear"), _warp(mask, theta, "nearest")[0].round().long()


class SyntheticSliceDataset(Dataset):
    """Synthetic slices written by `generate_synthetic` (fp16 images, uint8 masks, memory-mapped)."""

    def __init__(self, synth_dir: Path | str):
        self.dir = Path(synth_dir)
        self._img = self._msk = None
        self._n = len(np.load(self.dir / "synth_masks.npy", mmap_mode="r"))

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int):
        if self._img is None:
            self._img = np.load(self.dir / "synth_images.npy", mmap_mode="r")
            self._msk = np.load(self.dir / "synth_masks.npy", mmap_mode="r")
        return (torch.from_numpy(np.array(self._img[idx]).astype(np.float32)),
                torch.from_numpy(np.array(self._msk[idx]).astype(np.int64)))

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_img"] = state["_msk"] = None
        return state


def mixed_sampler(n_real: int, n_extra: int, extra_frac: float, num_samples: int) -> WeightedRandomSampler:
    """Sampler over ConcatDataset([real, extra]) giving `extra_frac` of the draws to the extra part."""
    w = torch.cat([torch.full((n_real,), (1 - extra_frac) / max(n_real, 1)),
                   torch.full((n_extra,), extra_frac / max(n_extra, 1))]).double()
    return WeightedRandomSampler(w, num_samples=num_samples, replacement=True)


def concat(real: Dataset, extra: Dataset | None) -> Dataset:
    return real if extra is None else ConcatDataset([real, extra])


# ----------------------------------------------------------------------------------------------------------------
# datasets: label-to-image generator
# ----------------------------------------------------------------------------------------------------------------
class InpaintTrainDataset(Dataset):
    """Self-supervised pairs for the generator: (condition, real image, region, brain mask, loss weight).

    Region = tumour dilated by k px (plus, often, a random disc so that the generator also learns to fill healthy
    tissue where the label map is empty). The loss weight emphasises tumour pixels."""

    def __init__(self, volume_dir, rows: pd.DataFrame, deterministic: bool = False, seed: int = 0,
                 tumour_weight: float = 4.0, blob_prob: float = 0.3):
        self.src = SliceSource(volume_dir)
        self.patients, self.z = rows["patient"].to_numpy(), rows["z"].to_numpy()
        self.deterministic, self.seed = deterministic, seed
        self.tumour_weight, self.blob_prob = tumour_weight, blob_prob
        self._rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return len(self.patients)

    def _get_rng(self, idx: int) -> np.random.Generator:
        if self.deterministic:
            return np.random.default_rng(self.seed + idx)
        if self._rng is None:
            self._rng = np.random.default_rng((torch.initial_seed() + self.seed) % 2**32)
        return self._rng

    def __getitem__(self, idx: int):
        rng = self._get_rng(idx)
        image, mask = self.src.get(self.patients[idx], int(self.z[idx]))
        image, mask = torch.from_numpy(image), torch.from_numpy(mask.astype(np.int64))
        if not self.deterministic and rng.random() < 0.5:
            image, mask = image.flip(-1), mask.flip(-1)
        brain = (image != 0).any(dim=0, keepdim=True).float()
        k = 5 if self.deterministic else int(rng.integers(3, 11))
        region = _dilate((mask > 0).float()[None], k)
        if (rng.random() < self.blob_prob and not self.deterministic) or region.sum() == 0:
            ys, xs = torch.nonzero(brain[0], as_tuple=True)
            if len(ys):
                j = int(rng.integers(len(ys)))
                yy, xx = torch.meshgrid(torch.arange(mask.shape[0]), torch.arange(mask.shape[1]), indexing="ij")
                radius = rng.uniform(8, 25)
                region = torch.maximum(region, (((yy - ys[j]) ** 2 + (xx - xs[j]) ** 2) <= radius ** 2).float()[None])
        region = region * brain
        weight = 1.0 + self.tumour_weight * (mask > 0).float()[None]
        return build_condition(image, mask, region), image, region, brain, weight


class SynthCondDataset(Dataset):
    """Conditions for synthesis: a transformed label map of a rare-class slice placed in the brain of another patient.

    Sample i is reproducible (seeded by i). Returns (condition, donor image, region, new mask, source id, donor id)."""

    def __init__(self, volume_dir, index: pd.DataFrame, n_samples: int, seed: int = 0, rare_min_px: int = RARE_MIN_PX,
                 donor_tumour_max: int = 1500, donor_brain_min: int = 6000, brain_ratio: tuple[float, float] = (0.75, 1.33),
                 dilate_px: int = 5):
        self.src = SliceSource(volume_dir)
        self.sources = rare_rows(index, rare_min_px).reset_index(drop=True)
        donors = index[(index["tumour_px"] <= donor_tumour_max) & (index["brain_px"] >= donor_brain_min)]
        self.donors = donors.sort_values("brain_px").reset_index(drop=True)
        if self.sources.empty or self.donors.empty:
            raise ValueError("no source or donor slices in the index")
        self.donor_brain = self.donors["brain_px"].to_numpy()
        self.n_samples, self.seed, self.rare_min_px = n_samples, seed, rare_min_px
        self.brain_ratio, self.dilate_px = brain_ratio, dilate_px

    def __len__(self) -> int:
        return self.n_samples

    def _pick_donor(self, rng, source) -> pd.Series | None:
        lo = np.searchsorted(self.donor_brain, source["brain_px"] * self.brain_ratio[0], "left")
        hi = np.searchsorted(self.donor_brain, source["brain_px"] * self.brain_ratio[1], "right")
        for _ in range(10):
            if hi <= lo:
                return None
            d = self.donors.iloc[int(rng.integers(lo, hi))]
            if d["patient"] != source["patient"]:
                return d
        return None

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed * 1_000_003 + idx)
        for attempt in range(30):
            source = self.sources.iloc[int(rng.integers(len(self.sources)))]
            donor = self._pick_donor(rng, source)
            if donor is None:
                continue
            _, src_mask = self.src.get(source["patient"], int(source["z"]))
            d_image, d_mask = self.src.get(donor["patient"], int(donor["z"]))
            d_image, d_mask = torch.from_numpy(d_image), torch.from_numpy(d_mask.astype(np.int64))
            brain = (d_image != 0).any(dim=0, keepdim=True).float()
            inner = -F.max_pool2d(-brain[None], 41, 1, 20)[0, 0] > 0          # brain pixels >= 20 px from the edge
            ys, xs = torch.nonzero(inner, as_tuple=True)
            if len(ys) == 0:
                continue
            j = int(rng.integers(len(ys)))
            target = _norm(torch.stack([xs[j].float(), ys[j].float()]), brain.shape[-1])
            m = torch.from_numpy(src_mask.astype(np.float32))[None]
            theta = _theta(math.radians(rng.uniform(-25, 25)), rng.uniform(0.85, 1.2), bool(rng.random() < 0.5),
                           _centroid(m[0]), target)
            new = (_warp(m, theta, "nearest")[0].round().long()) * brain[0].long()
            kept = (new > 0).sum().item() / max((m > 0).sum().item(), 1)
            rare = ((new == 3) | (new == 4)).sum().item()
            if kept >= 0.9 and rare >= self.rare_min_px // 2:
                break
        else:                                           # no valid placement found: fall back to the next sample
            return self[(idx + 1) % self.n_samples]
        region = _dilate(((d_mask > 0) | (new > 0)).float()[None], self.dilate_px) * brain
        cond = build_condition(d_image, new, region)
        return (cond, d_image, region, new, f"{source['patient']}:{int(source['z'])}", f"{donor['patient']}:{int(donor['z'])}")


@torch.no_grad()
def compose(generator: torch.nn.Module, cond: torch.Tensor, donor: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """Donor image outside the region, generated tissue inside it, zero outside the brain. All tensors on the device."""
    device = cond.device
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        fake = generator(cond.contiguous(memory_format=torch.channels_last))
    brain = cond[:, -1:]
    return brain * (region * fake.float() + (1 - region) * donor)


@torch.no_grad()
def generate_synthetic(generator: torch.nn.Module, dataset: SynthCondDataset, out_dir: Path | str, device,
                       batch_size: int = 32, num_workers: int = 6, overwrite: bool = False) -> int:
    """Writes `synth_images.npy` (N,4,H,W) fp16, `synth_masks.npy` (N,H,W) uint8 and `synth_meta.csv`. Skips if complete."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = out_dir / "synth_done.json"
    n = len(dataset)
    if done.exists() and not overwrite and json.loads(done.read_text()).get("n") == n:
        return n
    done.unlink(missing_ok=True)
    images = np.lib.format.open_memmap(out_dir / "synth_images.npy", mode="w+", dtype=np.float16, shape=(n, 4, 224, 224))
    masks = np.lib.format.open_memmap(out_dir / "synth_masks.npy", mode="w+", dtype=np.uint8, shape=(n, 224, 224))
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                                         persistent_workers=False)
    generator.eval()
    meta, pos = [], 0
    for cond, donor, region, new, src_id, don_id in tqdm(loader, desc="Synthesising", unit="batch"):
        out = compose(generator, cond.to(device), donor.to(device), region.to(device)).cpu()
        b = len(out)
        images[pos:pos + b] = out.numpy().astype(np.float16)
        masks[pos:pos + b] = new.numpy().astype(np.uint8)
        meta += list(zip(src_id, don_id))
        pos += b
    images.flush(), masks.flush()
    pd.DataFrame(meta, columns=["mask_from", "donor"]).to_csv(out_dir / "synth_meta.csv", index=False)
    done.write_text(json.dumps({"n": n}))
    return n
