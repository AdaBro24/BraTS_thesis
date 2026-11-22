"""pix2pix-style trainer for the inpainting label-to-image generator (see `brain_mri.data.synthetic_slices`)."""
from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from brain_mri.models.losses import masked_ssim


def _ssim_region(pred: torch.Tensor, target: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """Mean SSIM over the four modalities inside `region`; pred/target (B,4,H,W), region (B,1,H,W)."""
    b, c, h, w = pred.shape
    return masked_ssim(pred.reshape(b * c, 1, h, w), target.reshape(b * c, 1, h, w), region.repeat_interleave(c, dim=0))


class Label2ImageTrainer:
    """Generator loss: BCE(D(cond, composite), real) + lambda * (weighted L1 in the region + (1 - SSIM in the region)).

    The *composite* (donor outside the region, generated tissue inside) is what the discriminator sees, so seams at
    the region border are penalised too. The checkpoint with the best validation SSIM inside the region is kept."""

    def __init__(self, generator: nn.Module, discriminator: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                 device: torch.device, checkpoint_path: Path | str, lambda_recon: float = 100.0, lr: float = 2e-4):
        self.device = torch.device(device)
        self.G = generator.to(self.device, memory_format=torch.channels_last)
        self.D = discriminator.to(self.device, memory_format=torch.channels_last)
        self.train_loader, self.val_loader = train_loader, val_loader
        self.opt_g = torch.optim.Adam(self.G.parameters(), lr=lr, betas=(0.5, 0.999))
        self.opt_d = torch.optim.Adam(self.D.parameters(), lr=lr, betas=(0.5, 0.999))
        self.adv = nn.BCEWithLogitsLoss()
        self.lambda_recon = lambda_recon
        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.use_amp = self.device.type == "cuda"
        self.best_ssim = -1.0
        self.history = {"epoch": [], "minutes": [], "loss_g_adv": [], "loss_g_recon": [], "loss_d": [], "val_l1": [], "val_ssim": []}
        torch.backends.cudnn.benchmark = True

    def _batch(self, batch):
        cond, image, region, brain, weight = (t.to(self.device, non_blocking=True) for t in batch)
        return cond, image, region, brain, weight

    def _generate(self, cond, image, region, brain):
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
            raw = self.G(cond.contiguous(memory_format=torch.channels_last))
        raw = raw.float()
        return raw, brain * (region * raw + (1 - region) * image)

    def _d(self, cond, img):
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
            return self.D(cond, img).float()

    def train_epoch(self) -> tuple[float, float, float]:
        self.G.train(), self.D.train()
        sums = [0.0, 0.0, 0.0]
        for batch in tqdm(self.train_loader, desc="GAN training", leave=False):
            cond, image, region, brain, weight = self._batch(batch)
            raw, comp = self._generate(cond, image, region, brain)

            self.opt_d.zero_grad(set_to_none=True)
            d_real, d_fake = self._d(cond, image), self._d(cond, comp.detach())
            loss_d = 0.5 * (self.adv(d_real, torch.ones_like(d_real)) + self.adv(d_fake, torch.zeros_like(d_fake)))
            loss_d.backward()
            self.opt_d.step()

            self.opt_g.zero_grad(set_to_none=True)
            d_fake = self._d(cond, comp)
            loss_adv = self.adv(d_fake, torch.ones_like(d_fake))
            wr = weight * region
            l1 = ((raw - image).abs() * wr).sum() / (wr.sum() * image.shape[1]).clamp_min(1.0)
            recon = l1 + (1.0 - _ssim_region(comp, image, region))
            (loss_adv + self.lambda_recon * recon).backward()
            self.opt_g.step()

            sums[0] += loss_adv.item(); sums[1] += recon.item(); sums[2] += loss_d.item()
        n = max(len(self.train_loader), 1)
        return tuple(s / n for s in sums)

    @torch.no_grad()
    def validate(self) -> tuple[float, float]:
        self.G.eval()
        l1_sum = ssim_sum = 0.0
        n = 0
        for batch in self.val_loader:
            cond, image, region, brain, _ = self._batch(batch)
            raw, comp = self._generate(cond, image, region, brain)
            l1_sum += (((raw - image).abs() * region).sum() / (region.sum() * image.shape[1]).clamp_min(1.0)).item()
            ssim_sum += _ssim_region(comp, image, region).item()
            n += 1
        return l1_sum / max(n, 1), ssim_sum / max(n, 1)

    def fit(self, epochs: int, time_budget_min: float | None = None) -> dict:
        t0 = time.time()
        for epoch in range(1, epochs + 1):
            adv, recon, d = self.train_epoch()
            l1, ssim = self.validate()
            minutes = (time.time() - t0) / 60
            for k, v in zip(self.history, (epoch, minutes, adv, recon, d, l1, ssim)):
                self.history[k].append(v)
            print(f"Epoch [{epoch:02d}/{epochs:02d}] {minutes:5.1f} min | G adv {adv:.3f} recon {recon:.3f} | D {d:.3f} | "
                  f"val L1(region) {l1:.4f} SSIM(region) {ssim:.4f}")
            if ssim > self.best_ssim:
                self.best_ssim = ssim
                torch.save({"epoch": epoch, "model_state_dict": self.G.state_dict(), "best_ssim": ssim, "history": self.history},
                           self.checkpoint_path)
            if time_budget_min and minutes >= time_budget_min:
                print(f"Time budget of {time_budget_min} min reached, stopping.")
                break
        print(f"Best validation SSIM in the edit region: {self.best_ssim:.4f}")
        return self.history
