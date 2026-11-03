import torch
import torch.nn as nn


class PatchGANDiscriminator(nn.Module):
    """Conditional PatchGAN discriminator for pix2pix (Isola et al., 2017).

    Instead of one real/fake score per image it outputs a grid of scores, each one judging a
    small receptive-field patch (70x70 px for the default n_layers=3). That makes D focus on
    local texture and sharpness; global structure is enforced by the reconstruction loss of G.

    "Conditional" means D sees the pair (condition, image): the 3 available modalities
    concatenated with either the real or the synthesized missing modality. It therefore judges
    whether the image is plausible *for this patient*, not just whether it looks like an MRI.

    Output is a map of raw logits, shape (B, 1, H', W') -- e.g. (B, 1, 28, 28) for 240x240
    inputs. There is no sigmoid: use it with nn.BCEWithLogitsLoss.
    """

    def __init__(self, in_channels: int = 4, base_features: int = 64, n_layers: int = 3):
        """
        Args:
            in_channels: channels of condition + image, i.e. 3 input modalities + 1 target = 4.
            base_features: width of the first conv; doubles every layer up to 8x.
            n_layers: number of stride-2 downsampling blocks; sets the patch size (3 -> 70x70).
        """
        super().__init__()

        # First block has no normalization (as in the original pix2pix).
        layers = [
            nn.Conv2d(in_channels, base_features, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        features = base_features
        for i in range(1, n_layers + 1):
            prev, features = features, base_features * min(2 ** i, 8)
            # Last block keeps stride 1 so the patch grid stays dense instead of shrinking further.
            stride = 2 if i < n_layers else 1
            layers += [
                # bias=False: the normalization layer that follows has its own affine shift.
                nn.Conv2d(prev, features, kernel_size=4, stride=stride, padding=1, bias=False),
                # InstanceNorm (not BatchNorm): stable for small batches, GAN-friendly.
                nn.InstanceNorm2d(features, affine=True),
                nn.LeakyReLU(0.2, inplace=True),
            ]

        # Final 1-channel conv: one logit per patch.
        layers.append(nn.Conv2d(features, 1, kernel_size=4, stride=1, padding=1))
        self.model = nn.Sequential(*layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        # N(0, 0.02) init from the DCGAN/pix2pix recipe; helps early GAN training stability.
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, condition: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        """
        Args:
            condition: (B, 3, H, W) the available input modalities.
            image: (B, 1, H, W) real target or generator output.
        Returns:
            (B, 1, H', W') patch logits (higher = "looks real").
        """
        return self.model(torch.cat([condition, image], dim=1))
