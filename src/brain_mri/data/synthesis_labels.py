"""Missing-modality synthesis dataset that also returns the segmentation labels (for per-region evaluation)."""
from __future__ import annotations

import torch

from brain_mri.data.dataset import ModalitySynthesisDataset


class ModalitySynthesisLabelDataset(ModalitySynthesisDataset):
    """(inputs (3,H,W), target (1,H,W), brain mask (1,H,W), labels (1,H,W) long with 0 bg, 1 NCR, 2 ED, 3 ET, 4 RC)."""

    def __getitem__(self, idx: int):
        data = torch.load(self.files[idx], weights_only=True)
        image = data["image"]
        inputs = image[self.input_idx]
        brain_mask = (inputs != 0).any(dim=0, keepdim=True).float()
        labels = data["mask"].long().reshape(1, *image.shape[-2:])
        return inputs, image[self.target_idx: self.target_idx + 1], brain_mask, labels
