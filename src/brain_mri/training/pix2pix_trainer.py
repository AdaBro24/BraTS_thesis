from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from brain_mri.training.synthesis_trainer import SynthesisTrainer


class Pix2PixTrainer(SynthesisTrainer):
    """pix2pix: generator trained against a conditional PatchGAN discriminator.

    Inherits validation, metrics (SSIM/PSNR/MAE in the brain mask), `fit` and checkpointing
    from SynthesisTrainer; only `__init__` and `train_epoch` differ. Validation and
    checkpoint selection concern the generator alone (`self.model`), by validation SSIM --
    the adversarial loss is not a quality measure (it oscillates by design).

    Losses:
        D:  0.5 * [BCE(D(x, y), 1) + BCE(D(x, G(x)), 0)]
        G:  BCE(D(x, G(x)), 1) + lambda_recon * criterion(G(x), y, mask)
    `criterion` is the reconstruction loss with signature (pred, target, mask), e.g.
    MaskedL1SSIMLoss. It keeps G faithful to the ground truth, while the adversarial term
    adds sharpness/realism that plain L1/SSIM regression blurs away.
    """

    def __init__(
            self,
            generator: nn.Module,
            discriminator: nn.Module,
            train_loader: DataLoader,
            val_loader: DataLoader,
            criterion: nn.Module,
            optimizer_g: torch.optim.Optimizer,
            optimizer_d: torch.optim.Optimizer,
            lambda_recon: float = 100.0,
            device: torch.device | str = 'cuda' if torch.cuda.is_available() else 'cpu',
            checkpoint_dir: Path | str = 'checkpoints',
            checkpoint_name: str = 'best_pix2pix_generator.pt',
            scheduler_g: torch.optim.lr_scheduler.LRScheduler | None = None,
            scheduler_d: torch.optim.lr_scheduler.LRScheduler | None = None,
            data_range: float = 6.0,
            ):
        # The parent treats the generator as "the model" and its optimizer as "the optimizer",
        # so validate_epoch / fit / checkpointing operate on G without any change.
        super().__init__(
            generator, train_loader, val_loader, criterion, optimizer_g,
            device=device, checkpoint_dir=checkpoint_dir, checkpoint_name=checkpoint_name,
            scheduler=scheduler_g, data_range=data_range,
        )
        self.discriminator = discriminator.to(self.device, memory_format=torch.channels_last)
        self.optimizer_d = optimizer_d
        self.scheduler_d = scheduler_d
        # Weight of the reconstruction term relative to the adversarial one. With a large value
        # G stays close to the target (like plain U-Net) and the GAN term only sharpens details.
        self.lambda_recon = lambda_recon
        # Takes raw logits (D has no sigmoid), numerically safer than sigmoid + BCELoss.
        self.adv_criterion = nn.BCEWithLogitsLoss()
        # Per-epoch means of the components, in addition to the parent's history entries
        # (train_loss there is the total generator loss).
        self.history.update({"train_loss_g_adv": [], "train_loss_g_recon": [], "train_loss_d": []})

    def _discriminate(self, inputs, image, mask):
        """Runs D on (inputs, image) and returns float32 patch logits.

        `image` is multiplied by the brain mask first: the background is exactly 0 for the
        real target, but the generator output there is arbitrary (the loss never constrains
        it), so without masking D could separate real from fake just by looking at the background.
        """
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
            return self.discriminator(inputs, image * mask).float()

    def train_epoch(self) -> float:
        """One epoch of alternating D and G updates; returns the mean total generator loss."""
        self.model.train()
        self.discriminator.train()
        sums = {"g": 0.0, "adv": 0.0, "recon": 0.0, "d": 0.0}

        pbar = tqdm(self.train_loader, desc="Training", leave=False)
        for inputs, target, mask in pbar:
            inputs = inputs.to(self.device, non_blocking=True, memory_format=torch.channels_last)
            target = target.to(self.device, non_blocking=True)
            mask = mask.to(self.device, non_blocking=True)

            # One generator forward shared by both steps. The loss is computed in float32
            # (cast after autocast), as in SynthesisTrainer._forward.
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                fake = self.model(inputs)
            fake = fake.float()

            # --- Discriminator step: push real pairs towards 1 and fake pairs towards 0 ---
            # fake.detach(): the D loss must not backpropagate into G.
            self.optimizer_d.zero_grad(set_to_none=True)
            d_real = self._discriminate(inputs, target, mask)
            d_fake = self._discriminate(inputs, fake.detach(), mask)
            loss_d = 0.5 * (
                self.adv_criterion(d_real, torch.ones_like(d_real))
                + self.adv_criterion(d_fake, torch.zeros_like(d_fake))
            )
            loss_d.backward()
            self.optimizer_d.step()

            # --- Generator step: fool D (target label 1) and stay close to the ground truth ---
            # D is evaluated again, now with the weights just updated. Its parameters get
            # gradients here too, but they are cleared at the next optimizer_d.zero_grad()
            # and optimizer_d does not step in this phase, so D is left untouched.
            self.optimizer.zero_grad(set_to_none=True)
            d_fake = self._discriminate(inputs, fake, mask)
            loss_adv = self.adv_criterion(d_fake, torch.ones_like(d_fake))
            loss_recon = self.criterion(fake, target, mask)
            loss_g = loss_adv + self.lambda_recon * loss_recon
            loss_g.backward()
            self.optimizer.step()

            sums["g"] += loss_g.item()
            sums["adv"] += loss_adv.item()
            sums["recon"] += loss_recon.item()
            sums["d"] += loss_d.item()
            pbar.set_postfix(G=f"{loss_g.item():.3f}", D=f"{loss_d.item():.3f}")

        n = len(self.train_loader)
        self.history["train_loss_g_adv"].append(sums["adv"] / n)
        self.history["train_loss_g_recon"].append(sums["recon"] / n)
        self.history["train_loss_d"].append(sums["d"] / n)

        # The generator scheduler is stepped by SynthesisTrainer.fit; D's is stepped here.
        if self.scheduler_d is not None:
            self.scheduler_d.step()

        return sums["g"] / n
