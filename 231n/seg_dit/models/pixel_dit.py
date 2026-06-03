"""
models/pixel_dit.py - Pixel-space DiT refiner for 2D BraTS masks.

The model predicts flow-matching velocity directly in WT/TC/ET mask space,
conditioned on MRI channels and a frozen nnU-Net coarse probability mask.
"""

import torch
import torch.nn as nn
from torch import Tensor

from models.standard_dit import DiTBlock, timestep_embedding


class PixelDiT(nn.Module):
    """
    Pixel-space DiT for mask refinement.

    Args:
        input_size: Spatial image/mask size. MVP assumes square 192x192 slices.
        patch_size: Patch size for tokenization.
        mask_channels: Number of refined mask channels, WT/TC/ET = 3.
        mri_channels: Number of MRI channels, T1/T1ce/T2/FLAIR = 4.
    """

    def __init__(
        self,
        input_size: int = 192,
        patch_size: int = 4,
        mask_channels: int = 3,
        mri_channels: int = 4,
        hidden_size: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        if input_size % patch_size != 0:
            raise ValueError("input_size must be divisible by patch_size")

        self.input_size = input_size
        self.patch_size = patch_size
        self.mask_channels = mask_channels
        self.mri_channels = mri_channels
        self.out_channels = mask_channels
        self.num_patches = (input_size // patch_size) ** 2

        in_channels = mask_channels + mask_channels + mri_channels
        self.patch_embed = nn.Conv2d(
            in_channels, hidden_size,
            kernel_size=patch_size, stride=patch_size, bias=True
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, hidden_size))
        nn.init.normal_(self.pos_embed, std=0.02)

        self.t_embed = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.SiLU(),
            nn.Linear(hidden_size * 4, hidden_size),
        )
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio, cond_dim=hidden_size)
            for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.final_proj = nn.Linear(
            hidden_size, mask_channels * patch_size * patch_size
        )
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def unpatchify(self, x: Tensor) -> Tensor:
        p = self.patch_size
        h = w = self.input_size // p
        B = x.shape[0]
        x = x.reshape(B, h, w, self.out_channels, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        return x.reshape(B, self.out_channels, h * p, w * p)

    def _check_inputs(self, x_t: Tensor, image: Tensor, coarse_prob: Tensor, t: Tensor) -> None:
        if x_t.shape[1] != self.mask_channels:
            raise RuntimeError(f"x_t has {x_t.shape[1]} channels, expected {self.mask_channels}")
        if coarse_prob.shape != x_t.shape:
            raise RuntimeError(
                f"coarse_prob shape {tuple(coarse_prob.shape)} != x_t {tuple(x_t.shape)}"
            )
        if image.shape[1] != self.mri_channels or image.shape[-2:] != x_t.shape[-2:]:
            raise RuntimeError(
                f"image shape {tuple(image.shape)} is incompatible with x_t {tuple(x_t.shape)}"
            )
        if x_t.shape[-2:] != (self.input_size, self.input_size):
            raise RuntimeError(
                f"x_t spatial shape {tuple(x_t.shape[-2:])} != {(self.input_size, self.input_size)}"
            )
        if t.ndim != 1 or t.shape[0] != x_t.shape[0]:
            raise RuntimeError(f"t shape {tuple(t.shape)} must be ({x_t.shape[0]},)")

    def forward(self, x_t: Tensor, image: Tensor, coarse_prob: Tensor, t: Tensor) -> Tensor:
        """
        Predict flow velocity.

        x_t: noisy mask state, (B, 3, H, W)
        image: MRI conditioning, (B, 4, H, W)
        coarse_prob: nnU-Net probabilities, (B, 3, H, W)
        t: continuous time in [0, 1], (B,)
        """
        self._check_inputs(x_t, image, coarse_prob, t)

        x = torch.cat([x_t, coarse_prob, image], dim=1)
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)
        x = x + self.pos_embed

        t_emb = timestep_embedding(t.float() * 1000.0, x.shape[-1])
        c = self.t_embed(t_emb)
        for block in self.blocks:
            x = block(x, c)

        x = self.final_norm(x)
        x = self.final_proj(x)
        return self.unpatchify(x)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
