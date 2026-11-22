"""Trainer of the conditional diffusion model (see `brain_mri.models.diffusion`)."""
from __future__ import annotations

import copy
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from brain_mri.models.diffusion import VelocityDiffusion
from brain_mri.models.losses import masked_ssim


class DiffusionTrainer:
    """AdamW + linear warm-up + cosine decay, gradient clipping, EMA of the weights.

    One "epoch" is `steps_per_epoch` optimizer steps drawn from the (shuffled, endlessly cycled) training loader, so the
    schedule is defined in steps and does not depend on the size of the dataset. After every epoch the **EMA** model is
    validated: (a) velocity MSE with a fixed noise and time seed, (b) SSIM / PSNR / MAE of *sampled* images (DDIM,
    `val_steps` steps, fixed seed) on a fixed subset of validation slices. The checkpoint with the best sampled SSIM is
    kept; the training loss of a diffusion model is not a measure of image quality."""

    def __init__(self, model: nn.Module, diffusion: VelocityDiffusion, train_loader: DataLoader, val_loader: DataLoader,
                 device: torch.device | str, checkpoint_path: Path | str, lr: float = 2e-4, weight_decay: float = 0.0,
                 ema_decay: float = 0.999, warmup_steps: int = 500, grad_clip: float = 1.0, val_slices: int = 96,
                 val_steps: int = 20, val_batch: int = 32, data_range: float = 6.0):
        self.device = torch.device(device)
        self.model = model.to(self.device, memory_format=torch.channels_last)
        self.ema = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.ema_decay = ema_decay
        self.diffusion = diffusion
        self.train_loader = train_loader
        ds = val_loader.dataset
        stride = max(len(ds) // val_slices, 1)
        self.val_loader = DataLoader(Subset(ds, range(0, len(ds), stride)[:val_slices]), batch_size=val_batch, shuffle=False, num_workers=0)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.lr, self.warmup, self.grad_clip = lr, warmup_steps, grad_clip
        self.val_steps, self.data_range = val_steps, data_range
        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.best_ssim = -1.0
        self.step = 0
        self.history = {"epoch": [], "minutes": [], "train_loss": [], "val_loss": [], "val_ssim": [], "val_psnr": [], "val_mae": [], "lr": []}
        torch.backends.cudnn.benchmark = True

    def _lr_at(self, step: int, total: int) -> float:
        if step < self.warmup:
            return self.lr * (step + 1) / self.warmup
        progress = (step - self.warmup) / max(total - self.warmup, 1)
        return 1e-6 + 0.5 * (self.lr - 1e-6) * (1 + torch.cos(torch.tensor(progress * 3.141592653589793)).item())

    @torch.no_grad()
    def _ema_update(self) -> None:
        d = min(self.ema_decay, (1 + self.step) / (10 + self.step))        # faster EMA in the first steps
        e, m = list(self.ema.parameters()), list(self.model.parameters())
        torch._foreach_mul_(e, d)
        torch._foreach_add_(e, m, alpha=1 - d)

    def _batch(self, batch):
        inputs, target, mask = batch[:3]
        return (inputs.to(self.device, non_blocking=True, memory_format=torch.channels_last),
                target.to(self.device, non_blocking=True), mask.to(self.device, non_blocking=True))

    def train_steps(self, n_steps: int, total_steps: int, it) -> float:
        self.model.train()
        run, pbar = 0.0, tqdm(range(n_steps), desc="Training", leave=False)
        for _ in pbar:
            try:
                batch = next(it)
            except StopIteration:
                it = iter(self.train_loader)
                batch = next(it)
            cond, x0, mask = self._batch(batch)
            for g in self.opt.param_groups:
                g["lr"] = self._lr_at(self.step, total_steps)
            self.opt.zero_grad(set_to_none=True)
            loss = self.diffusion.loss(self.model, cond, x0, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.opt.step()
            self.step += 1
            self._ema_update()
            run += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        return run / n_steps, it

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        g = torch.Generator(device=self.device).manual_seed(0)
        loss_sum = ssim_sum = sq = ab = n_px = 0.0
        n_batches = 0
        for batch in self.val_loader:
            cond, x0, mask = self._batch(batch)
            b = x0.shape[0]
            t = torch.rand(b, device=self.device, generator=g)
            noise = torch.randn(x0.shape, device=self.device, generator=g)
            loss_sum += self.diffusion.loss(self.ema, cond, x0, mask, t=t, noise=noise).item()
            pred = self.diffusion.sample(self.ema, cond, mask, steps=self.val_steps, generator=g)
            diff = (pred - x0) * mask
            sq += (diff ** 2).sum().item(); ab += diff.abs().sum().item(); n_px += mask.sum().item()
            ssim_sum += masked_ssim(pred, x0, mask, data_range=self.data_range).item()
            n_batches += 1
        mse = sq / max(n_px, 1.0)
        return {"val_loss": loss_sum / n_batches, "val_ssim": ssim_sum / n_batches,
                "val_psnr": 10.0 * torch.log10(torch.tensor(self.data_range ** 2 / max(mse, 1e-12))).item(), "val_mae": ab / max(n_px, 1.0)}

    @property
    def last_path(self) -> Path:
        return self.checkpoint_path.with_name(self.checkpoint_path.stem + ".last.pt")

    def _resume(self) -> int:
        """Restores the state saved after the last finished epoch (model, EMA, optimizer, step, history); returns that epoch."""
        s = torch.load(self.last_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(s["model_state_dict"]); self.ema.load_state_dict(s["ema_state_dict"])
        self.opt.load_state_dict(s["optimizer_state_dict"])
        self.step, self.best_ssim, self.history = s["step"], s["best_ssim"], s["history"]
        print(f"Resumed from {self.last_path.name}: epoch {s['epoch']}, step {self.step}, best SSIM {self.best_ssim:.4f}")
        return s["epoch"]

    def fit(self, epochs: int, steps_per_epoch: int, time_budget_min: float | None = None, resume: bool = False) -> dict:
        """`resume=True` continues from `<checkpoint>.last.pt` if it exists (use the same `epochs` and `steps_per_epoch` as before)."""
        total = epochs * steps_per_epoch
        start = self._resume() if resume and self.last_path.exists() else 0
        t0, it = time.time() - (self.history["minutes"][-1] * 60 if self.history["minutes"] else 0), iter(self.train_loader)
        print(f"{epochs} epochs x {steps_per_epoch} steps = {total} steps on {self.device}")
        for epoch in range(start + 1, epochs + 1):
            train_loss, it = self.train_steps(steps_per_epoch, total, it)
            m = self.validate()
            minutes = (time.time() - t0) / 60
            for k, v in zip(self.history, (epoch, minutes, train_loss, m["val_loss"], m["val_ssim"], m["val_psnr"], m["val_mae"],
                                           self.opt.param_groups[0]["lr"])):
                self.history[k].append(v)
            print(f"Epoch [{epoch:02d}/{epochs:02d}] {minutes:6.1f} min | train v-MSE {train_loss:.4f} | val v-MSE {m['val_loss']:.4f} | "
                  f"EMA samples ({self.val_steps} steps): SSIM {m['val_ssim']:.4f} PSNR {m['val_psnr']:.2f} dB MAE {m['val_mae']:.4f}")
            if m["val_ssim"] > self.best_ssim:
                self.best_ssim = m["val_ssim"]
                torch.save({"epoch": epoch, "step": self.step, "ema_state_dict": self.ema.state_dict(),
                            "model_state_dict": self.model.state_dict(), "best_ssim": self.best_ssim, "history": self.history},
                           self.checkpoint_path)
                print("  saved new best checkpoint")
            torch.save({"epoch": epoch, "step": self.step, "model_state_dict": self.model.state_dict(), "ema_state_dict": self.ema.state_dict(),
                        "optimizer_state_dict": self.opt.state_dict(), "best_ssim": self.best_ssim, "history": self.history}, self.last_path)
            if time_budget_min and minutes >= time_budget_min:
                print(f"Time budget of {time_budget_min} min reached, stopping.")
                break
        print(f"Best validation SSIM of EMA samples: {self.best_ssim:.4f}")
        return self.history
