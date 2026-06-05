"""ROI U-Net for gated ET boundary refinement (Phase 2)."""

import torch
import torch.nn as nn
from torch import Tensor

from models.nnunet_lite import DownBlock, ResidualBlock, UpBlock


class ROIETRefiner(nn.Module):
    """
    Lightweight U-Net refining ET inside a cropped ROI.

    Input (B, 4, H, W): T1ce, FLAIR, coarse ET prob, coarse ET surface band.
    Output (B, 1, H, W): refined ET probability (sigmoid applied in forward).
    """

    def __init__(
        self,
        in_channels: int = 4,
        features: tuple[int, ...] = (16, 32, 64, 128),
        dropout: float = 0.1,
    ):
        super().__init__()
        f = features
        self.stem = ResidualBlock(in_channels, f[0], dropout)
        self.enc1 = DownBlock(f[0], f[1], dropout)
        self.enc2 = DownBlock(f[1], f[2], dropout)
        self.enc3 = DownBlock(f[2], f[3], dropout)
        self.bottleneck = ResidualBlock(f[3], f[3], dropout)
        self.dec3 = UpBlock(f[3], f[2], f[2], dropout)
        self.dec2 = UpBlock(f[2], f[1], f[1], dropout)
        self.dec1 = UpBlock(f[1], f[0], f[0], dropout)
        self.head = nn.Conv2d(f[0], 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: Tensor) -> Tensor:
        s0 = self.stem(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        b = self.bottleneck(s3)
        d3 = self.dec3(b, s2)
        d2 = self.dec2(d3, s1)
        d1 = self.dec1(d2, s0)
        return torch.sigmoid(self.head(d1))

    @staticmethod
    def blend_roi(
        coarse_et: Tensor,
        pred_et: Tensor,
        residual_scale: float = 1.0,
    ) -> Tensor:
        """Residual blend inside ROI: coarse + scale * (pred - coarse)."""
        delta = pred_et - coarse_et
        return (coarse_et + residual_scale * delta).clamp(0.0, 1.0)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
