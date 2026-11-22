import torch
from torch import nn


def _norm(kind: str, channels: int) -> nn.Module:
    if kind == "instance":
        return nn.InstanceNorm3d(channels, affine=True)
    if kind == "batch":
        return nn.BatchNorm3d(channels)
    raise ValueError(f"Unknown norm '{kind}' (use 'instance' or 'batch')")


class DoubleConv3d(nn.Module):
    """(Conv3d -> Norm -> ReLU) x 2"""

    def __init__(self, in_channels: int, out_channels: int, norm: str = "instance"):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _norm(norm, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _norm(norm, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class UNet3D(nn.Module):
    """Classic 3D U-Net, same layout as the 2D `UNet` (4 levels + bottleneck, transposed-conv decoder).

    Differences from the 2D model: 3D ops, `base_features=32` by default (64 does not fit comfortably
    with 96^3 patches) and InstanceNorm by default (stable for the tiny batch sizes used in 3D).
    Input spatial sizes must be divisible by 16.
    """

    def __init__(self, in_channels: int = 4, num_classes: int = 5, base_features: int = 32, norm: str = "instance"):
        super().__init__()
        f = base_features

        self.inc = DoubleConv3d(in_channels, f, norm)
        self.down1 = nn.Sequential(nn.MaxPool3d(2), DoubleConv3d(f, f * 2, norm))
        self.down2 = nn.Sequential(nn.MaxPool3d(2), DoubleConv3d(f * 2, f * 4, norm))
        self.down3 = nn.Sequential(nn.MaxPool3d(2), DoubleConv3d(f * 4, f * 8, norm))
        self.bottleneck = nn.Sequential(nn.MaxPool3d(2), DoubleConv3d(f * 8, f * 16, norm))

        self.up1 = nn.ConvTranspose3d(f * 16, f * 8, kernel_size=2, stride=2)
        self.conv1 = DoubleConv3d(f * 16, f * 8, norm)
        self.up2 = nn.ConvTranspose3d(f * 8, f * 4, kernel_size=2, stride=2)
        self.conv2 = DoubleConv3d(f * 8, f * 4, norm)
        self.up3 = nn.ConvTranspose3d(f * 4, f * 2, kernel_size=2, stride=2)
        self.conv3 = DoubleConv3d(f * 4, f * 2, norm)
        self.up4 = nn.ConvTranspose3d(f * 2, f, kernel_size=2, stride=2)
        self.conv4 = DoubleConv3d(f * 2, f, norm)

        self.outc = nn.Conv3d(f, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.bottleneck(x4)

        d1 = self.conv1(torch.cat([x4, self.up1(x5)], dim=1))
        d2 = self.conv2(torch.cat([x3, self.up2(d1)], dim=1))
        d3 = self.conv3(torch.cat([x2, self.up3(d2)], dim=1))
        d4 = self.conv4(torch.cat([x1, self.up4(d3)], dim=1))
        return self.outc(d4)
