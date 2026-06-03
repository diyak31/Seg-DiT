"""
models/nnunet_lite.py — Lightweight 2-D U-Net (nnU-Net-lite).

Designed to closely follow nnU-Net's design philosophy but scaled down
for fast training on a single A100:
  - Residual encoder + decoder blocks
  - Instance normalization (nnU-Net default)
  - Deep supervision on 3 decoder levels
  - 4 MRI channels in → 3 subregion channels out (WT, TC, ET)

Architecture:
    Input (4, H, W)
    ↓ EncBlock × 5  (channels: 32→64→128→256→320)
    ↓ Bottleneck
    ↑ DecBlock × 5  (skip connections from encoder)
    → 1×1 conv → (3, H, W) logits
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import List, Optional, Tuple


# ─────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────

class ResidualBlock(nn.Module):
    """
    Two Conv→IN→LeakyReLU layers with a residual connection.
    If in_channels != out_channels, uses a 1×1 conv for the shortcut.
    """

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch,  out_ch, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(out_ch, affine=True)
        self.norm2 = nn.InstanceNorm2d(out_ch, affine=True)
        self.act   = nn.LeakyReLU(0.01, inplace=True)
        self.drop  = nn.Dropout2d(p=dropout)
        self.shortcut = (
            nn.Conv2d(in_ch, out_ch, 1, bias=False)
            if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        skip = self.shortcut(x)
        x = self.act(self.norm1(self.conv1(x)))
        x = self.drop(x)
        x = self.norm2(self.conv2(x))
        return self.act(x + skip)


class DownBlock(nn.Module):
    """Strided conv (↓2) + ResidualBlock."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.1):
        super().__init__()
        self.down = nn.Conv2d(in_ch, in_ch, 2, stride=2, bias=False)
        self.res  = ResidualBlock(in_ch, out_ch, dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.res(self.down(x))


class UpBlock(nn.Module):
    """Bilinear upsample (↑2) + concat skip + ResidualBlock."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float = 0.1):
        super().__init__()
        self.res = ResidualBlock(in_ch + skip_ch, out_ch, dropout)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.res(torch.cat([x, skip], dim=1))


# ─────────────────────────────────────────────────────────────
# nnU-Net-lite
# ─────────────────────────────────────────────────────────────

class NNUNetLite(nn.Module):
    """
    Lightweight 2-D U-Net following nnU-Net design principles.

    Args:
        in_channels  : number of MRI modalities (4)
        out_channels : number of segmentation classes (3: WT, TC, ET)
        features     : channel sizes per encoder level
        dropout      : dropout probability in residual blocks
        deep_supervision : if True, returns predictions at 3 scales
    """

    def __init__(
        self,
        in_channels:      int = 4,
        out_channels:     int = 3,
        features:         Tuple[int, ...] = (32, 64, 128, 256, 320),
        dropout:          float = 0.1,
        deep_supervision: bool = True,
    ):
        super().__init__()
        self.deep_supervision = deep_supervision
        f = features

        # Stem: map MRI modalities to first feature map
        self.stem = ResidualBlock(in_channels, f[0], dropout)

        # Encoder
        self.enc1 = DownBlock(f[0], f[1], dropout)
        self.enc2 = DownBlock(f[1], f[2], dropout)
        self.enc3 = DownBlock(f[2], f[3], dropout)
        self.enc4 = DownBlock(f[3], f[4], dropout)

        # Bottleneck
        self.bottleneck = ResidualBlock(f[4], f[4], dropout)

        # Decoder
        self.dec4 = UpBlock(f[4], f[3], f[3], dropout)
        self.dec3 = UpBlock(f[3], f[2], f[2], dropout)
        self.dec2 = UpBlock(f[2], f[1], f[1], dropout)
        self.dec1 = UpBlock(f[1], f[0], f[0], dropout)

        # Output heads
        self.head_full  = nn.Conv2d(f[0], out_channels, 1)  # full resolution
        if deep_supervision:
            self.head_ds2 = nn.Conv2d(f[1], out_channels, 1)  # ×2 downsampled
            self.head_ds4 = nn.Conv2d(f[2], out_channels, 1)  # ×4 downsampled

    def forward(self, x: Tensor) -> Tensor | List[Tensor]:
        """
        Args:
            x : (B, 4, H, W) normalized MRI stack

        Returns:
            If deep_supervision=True: list of 3 tensors at different scales
              [full_res (B,3,H,W), ds2 (B,3,H/2,W/2), ds4 (B,3,H/4,W/4)]
            Else: (B, 3, H, W) logits
        """
        # Encoder
        s0 = self.stem(x)         # (B, f0, H,    W   )
        s1 = self.enc1(s0)        # (B, f1, H/2,  W/2 )
        s2 = self.enc2(s1)        # (B, f2, H/4,  W/4 )
        s3 = self.enc3(s2)        # (B, f3, H/8,  W/8 )
        s4 = self.enc4(s3)        # (B, f4, H/16, W/16)

        # Bottleneck
        b  = self.bottleneck(s4)  # (B, f4, H/16, W/16)

        # Decoder
        d4 = self.dec4(b,  s3)   # (B, f3, H/8,  W/8 )
        d3 = self.dec3(d4, s2)   # (B, f2, H/4,  W/4 )
        d2 = self.dec2(d3, s1)   # (B, f1, H/2,  W/2 )
        d1 = self.dec1(d2, s0)   # (B, f0, H,    W   )

        # Output
        out_full = self.head_full(d1)

        if self.deep_supervision:
            out_ds2 = self.head_ds2(d2)
            out_ds4 = self.head_ds4(d3)
            return [out_full, out_ds2, out_ds4]

        return out_full

    def predict(self, x: Tensor, threshold: float = 0.5) -> Tensor:
        """Run inference and return thresholded binary mask."""
        self.eval()
        with torch.no_grad():
            out = self.forward(x)
            if isinstance(out, list):
                out = out[0]
            return (torch.sigmoid(out) >= threshold).float()

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────
# Deep supervision loss helper
# ─────────────────────────────────────────────────────────────

def deep_supervision_loss(
    predictions: List[Tensor],
    target: Tensor,
    loss_fn: nn.Module,
    weights: Optional[List[float]] = None,
) -> Tuple[Tensor, dict]:
    """
    Computes weighted sum of losses at multiple scales.
    Target is downsampled to match each prediction's resolution.

    Default weights: [0.5, 0.25, 0.25] (full, ds2, ds4)
    """
    if weights is None:
        weights = [0.5, 0.25, 0.25]
    assert len(predictions) == len(weights)

    total_loss = 0.0
    loss_dict  = {}
    for i, (pred, w) in enumerate(zip(predictions, weights)):
        # Downsample target to match prediction size
        if pred.shape[-2:] != target.shape[-2:]:
            t = F.interpolate(
                target, size=pred.shape[-2:],
                mode="nearest"
            )
        else:
            t = target

        l, sub_dict = loss_fn(pred, t)
        total_loss = total_loss + w * l
        for k, v in sub_dict.items():
            loss_dict[f"scale{i}_{k}"] = v * w

    loss_dict["total_ds_loss"] = total_loss.item() if hasattr(total_loss, "item") else float(total_loss)
    return total_loss, loss_dict
