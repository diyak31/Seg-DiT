"""
models/standard_dit.py — Standard DiT Baseline (latent-space refinement).

Pipeline:
  1. Encode coarse mask into VAE latent space
  2. Condition DiT on MRI (projected to latent) + coarse mask latent
  3. Run DDPM denoising in latent space
  4. Decode refined latent → refined mask

This is the comparison baseline for Pixel-DiT. The key difference:
  Standard DiT  = VAE compression → latent denoising → VAE decode
  Pixel-DiT     = pixel-space denoising (no VAE)

The VAE compression is our hypothesis for why Standard DiT loses
boundary-level detail (information lost in the bottleneck).

Architecture:
  - VAE: stabilityai/sd-vae-ft-mse (4× spatial downsampling)
  - MRI encoder: lightweight conv projection → latent space
  - DiT blocks: standard multi-head self-attention + adaLN timestep cond.
  - DDPM scheduler: 1000 steps, squaredcos_cap_v2 beta schedule
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import List, Optional, Tuple


# ─────────────────────────────────────────────────────────────
# Timestep embedding (sinusoidal)
# ─────────────────────────────────────────────────────────────

def timestep_embedding(t: Tensor, dim: int, max_period: int = 10000) -> Tensor:
    """
    Sinusoidal timestep embedding.
    t   : (B,) integer timesteps
    dim : embedding dimension
    Returns (B, dim)
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=t.device)
        / half
    )
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


# ─────────────────────────────────────────────────────────────
# adaLN-Zero conditioning block
# ─────────────────────────────────────────────────────────────

class AdaLNZero(nn.Module):
    """
    Adaptive LayerNorm with zero-init shift/scale gates.
    Conditions each DiT block on timestep + context embedding.

    Following Peebles & Xie (DiT, 2023): the conditioning signal
    predicts (shift, scale, gate) for before/after attention and FFN.
    """

    def __init__(self, hidden_size: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        # 6 outputs: shift_attn, scale_attn, gate_attn, shift_ffn, scale_ffn, gate_ffn
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * hidden_size, bias=True),
        )
        # Zero-init so gates start at 0 (identity residual at init)
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x: Tensor, c: Tensor) -> Tuple[Tensor, ...]:
        """
        x : (B, N, D) token sequence
        c : (B, cond_dim) conditioning signal
        Returns modulated x and gate scalars.
        """
        shifts_scales = self.adaLN_modulation(c).chunk(6, dim=-1)
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = shifts_scales
        x_norm = self.norm(x)
        # Apply scale+shift to attention input
        x_a = x_norm * (1 + scale_a[:, None]) + shift_a[:, None]
        x_f = x_norm * (1 + scale_f[:, None]) + shift_f[:, None]
        return x_a, x_f, gate_a[:, None], gate_f[:, None]


# ─────────────────────────────────────────────────────────────
# DiT Block
# ─────────────────────────────────────────────────────────────

class DiTBlock(nn.Module):
    """Single DiT transformer block with adaLN-Zero conditioning."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0, cond_dim: int = 0):
        super().__init__()
        cond_dim = cond_dim or hidden_size
        self.ada_ln = AdaLNZero(hidden_size, cond_dim)
        self.attn = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=0.0, batch_first=True
        )
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, hidden_size),
        )

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        """
        x : (B, N, D)
        c : (B, cond_dim)
        """
        x_a, x_f, gate_a, gate_f = self.ada_ln(x, c)
        # Self-attention
        attn_out, _ = self.attn(x_a, x_a, x_a)
        x = x + gate_a * attn_out
        # FFN
        x = x + gate_f * self.ffn(x_f)
        return x


# ─────────────────────────────────────────────────────────────
# MRI Conditioning Encoder
# ─────────────────────────────────────────────────────────────

class MRIConditioningEncoder(nn.Module):
    """
    Projects 4-channel MRI from pixel space into a latent conditioning
    token that is summed with the timestep embedding.

    This is a 3-layer conv that maps (B, 4, H, W) → (B, latent_C, H/8, W/8)
    matching the VAE latent spatial resolution.
    """

    def __init__(self, in_channels: int = 4, out_channels: int = 4, scale_factor: int = 8):
        super().__init__()
        hidden = 32
        strides = self._get_strides(scale_factor)
        layers = [
            nn.Conv2d(in_channels, hidden, 3, stride=strides[0], padding=1),
            nn.GroupNorm(8, hidden), nn.SiLU(),
            nn.Conv2d(hidden, hidden * 2, 3, stride=strides[1], padding=1),
            nn.GroupNorm(8, hidden * 2), nn.SiLU(),
            nn.Conv2d(hidden * 2, out_channels, 3, stride=strides[2], padding=1),
        ]
        self.encoder = nn.Sequential(*layers)

    @staticmethod
    def _get_strides(scale_factor: int) -> List[int]:
        # Decompose scale_factor (e.g. 8 = 2×2×2)
        s = scale_factor
        out = []
        for _ in range(3):
            if s >= 2:
                out.append(2); s //= 2
            else:
                out.append(1)
        return out

    def forward(self, mri: Tensor) -> Tensor:
        """mri : (B, 4, H, W) → (B, out_channels, H/8, W/8)"""
        return self.encoder(mri)


# ─────────────────────────────────────────────────────────────
# Standard DiT (latent-space)
# ─────────────────────────────────────────────────────────────

class StandardDiT(nn.Module):
    """
    Standard DiT baseline for mask refinement in latent space.

    Inputs at each denoising step:
      - y_t           : noisy mask latent (B, 4, h, w) from VAE
      - mri_latent    : MRI conditioning latent (B, 4, h, w)
      - coarse_latent : coarse mask latent (B, 4, h, w)
      - t             : diffusion timestep (B,)

    The three latent tensors are concatenated → (B, 12, h, w),
    patchified, and processed by DiT blocks conditioned on timestep.

    Output: predicted noise ε of same shape as y_t.
    """

    def __init__(
        self,
        input_size:  int   = 24,     # h = w = 192 / 8
        patch_size:  int   = 2,
        in_channels: int   = 12,     # 3 latents × 4 channels
        out_channels: int  = 4,      # VAE latent channels
        hidden_size: int   = 512,
        depth:       int   = 8,
        num_heads:   int   = 8,
        mlp_ratio:   float = 4.0,
    ):
        super().__init__()
        self.patch_size   = patch_size
        self.input_size   = input_size
        self.out_channels = out_channels
        self.num_patches  = (input_size // patch_size) ** 2

        # Patchify projection
        self.patch_embed = nn.Conv2d(
            in_channels, hidden_size,
            kernel_size=patch_size, stride=patch_size, bias=True
        )

        # Learnable positional embeddings
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, hidden_size)
        )
        nn.init.normal_(self.pos_embed, std=0.02)

        # Timestep embedding
        self.t_embed = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.SiLU(),
            nn.Linear(hidden_size * 4, hidden_size),
        )

        # DiT blocks
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio, cond_dim=hidden_size)
            for _ in range(depth)
        ])

        # Final norm + unpatchify
        self.final_norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.final_proj = nn.Linear(
            hidden_size, out_channels * patch_size * patch_size
        )
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def unpatchify(self, x: Tensor) -> Tensor:
        """
        Inverse of patchify.
        x   : (B, num_patches, out_channels * p * p)
        out : (B, out_channels, H, W)
        """
        p  = self.patch_size
        h  = w = self.input_size // p
        B  = x.shape[0]
        x  = x.reshape(B, h, w, self.out_channels, p, p)
        x  = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        return x.reshape(B, self.out_channels, h * p, w * p)

    def forward(
        self,
        y_t:           Tensor,    # (B, 4, h, w) noisy mask latent
        mri_latent:    Tensor,    # (B, 4, h, w) MRI conditioning
        coarse_latent: Tensor,    # (B, 4, h, w) coarse mask latent
        t:             Tensor,    # (B,) integer timesteps
    ) -> Tensor:
        """Returns predicted noise ε of shape (B, 4, h, w)."""
        B = y_t.shape[0]

        # Concatenate conditioning
        x = torch.cat([y_t, mri_latent, coarse_latent], dim=1)  # (B, 12, h, w)

        # Patchify → tokens
        x = self.patch_embed(x)                                   # (B, D, h/p, w/p)
        x = x.flatten(2).transpose(1, 2)                         # (B, N, D)
        x = x + self.pos_embed                                    # (B, N, D)

        # Timestep conditioning
        t_emb = timestep_embedding(t, x.shape[-1])               # (B, D)
        c = self.t_embed(t_emb)                                   # (B, D)

        # DiT blocks
        for block in self.blocks:
            x = block(x, c)

        # Project to noise prediction
        x = self.final_norm(x)
        x = self.final_proj(x)                                    # (B, N, out_ch*p*p)
        return self.unpatchify(x)                                 # (B, 4, h, w)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────
# Full pipeline wrapper (VAE + DiT)
# ─────────────────────────────────────────────────────────────

class StandardDiTPipeline(nn.Module):
    """
    Full Standard DiT baseline pipeline.

    Wraps:
      - VAE encode/decode (from diffusers)
      - MRI conditioning encoder
      - StandardDiT denoiser
      - DDPM noise scheduler

    Usage:
        pipeline = StandardDiTPipeline.from_pretrained(cfg)
        # Training:
        loss = pipeline.training_step(mri, coarse_mask, gt_mask)
        # Inference:
        refined_mask = pipeline.refine(mri, coarse_mask)
    """

    def __init__(
        self,
        dit:          StandardDiT,
        mri_encoder:  MRIConditioningEncoder,
        vae:          Optional[nn.Module] = None,
        vae_scale:    float = 0.18215,    # sd-vae-ft-mse scale factor
        noise_scheduler=None,
    ):
        super().__init__()
        self.dit         = dit
        self.mri_encoder = mri_encoder
        self.vae         = vae
        self.vae_scale   = vae_scale
        self.scheduler   = noise_scheduler

    @torch.no_grad()
    def encode_to_latent(self, x: Tensor) -> Tensor:
        """
        Encode pixel-space mask (B, C, H, W) to VAE latent.
        Pads channels to 3 if needed (VAE expects RGB).
        """
        if self.vae is None:
            raise RuntimeError("VAE not loaded — call from_pretrained()")
        # VAE expects 3-channel input; replicate if needed
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] == 3:
            pass
        else:
            # Average to 3 channels
            x = x[:, :3]
        latent = self.vae.encode(x).latent_dist.sample()
        return latent * self.vae_scale

    @torch.no_grad()
    def decode_from_latent(self, z: Tensor) -> Tensor:
        """Decode VAE latent → pixel-space mask."""
        z = z / self.vae_scale
        return self.vae.decode(z).sample

    def forward(
        self,
        mri:         Tensor,   # (B, 4, H, W) normalized MRI
        coarse_mask: Tensor,   # (B, 3, H, W) coarse segmentation
        gt_mask:     Tensor,   # (B, 3, H, W) ground-truth (training only)
        t:           Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Training forward pass.
        Returns (noise_pred, noise_target) for DDPMLoss.
        """
        B, device = mri.shape[0], mri.device

        # Encode GT mask to latent
        gt_latent = self.encode_to_latent(gt_mask)        # (B, 4, h, w)

        # Sample random timesteps
        if t is None:
            t = torch.randint(
                0, self.scheduler.config.num_train_timesteps,
                (B,), device=device
            )

        # Add noise to GT latent
        noise = torch.randn_like(gt_latent)
        noisy_latent = self.scheduler.add_noise(gt_latent, noise, t)

        # Encode MRI for conditioning (conv-based, no VAE)
        mri_latent = self.mri_encoder(mri)               # (B, 4, h, w)

        # Encode coarse mask to latent
        coarse_latent = self.encode_to_latent(coarse_mask)  # (B, 4, h, w)

        # Predict noise
        noise_pred = self.dit(noisy_latent, mri_latent, coarse_latent, t)

        return noise_pred, noise

    @torch.no_grad()
    def refine(
        self,
        mri:         Tensor,
        coarse_mask: Tensor,
        num_steps:   int = 50,
        threshold:   float = 0.5,
    ) -> Tensor:
        """
        Inference: run DDPM denoising to refine coarse mask.
        Returns thresholded binary mask (B, 3, H, W).
        """
        self.eval()
        B, device = mri.shape[0], mri.device

        # Encode conditioning
        mri_latent    = self.mri_encoder(mri)
        coarse_latent = self.encode_to_latent(coarse_mask)

        # Start from pure noise in latent space
        shape = coarse_latent.shape
        latent = torch.randn(shape, device=device)

        # Set denoising timesteps
        self.scheduler.set_timesteps(num_steps)

        for t in self.scheduler.timesteps:
            t_batch = t.expand(B).to(device)
            noise_pred = self.dit(latent, mri_latent, coarse_latent, t_batch)
            latent = self.scheduler.step(noise_pred, t, latent).prev_sample

        # Decode latent to mask
        mask_pred = self.decode_from_latent(latent)    # (B, C, H, W)
        # Collapse to 3-channel binary mask
        if mask_pred.shape[1] != 3:
            mask_pred = mask_pred[:, :3]
        return (torch.sigmoid(mask_pred) >= threshold).float()

    @classmethod
    def from_config(cls, cfg) -> "StandardDiTPipeline":
        """Build pipeline from StandardDiTConfig (no pretrained VAE loading)."""
        dit = StandardDiT(
            input_size=cfg.input_size,
            patch_size=cfg.patch_size,
            hidden_size=cfg.hidden_size,
            depth=cfg.depth,
            num_heads=cfg.num_heads,
            mlp_ratio=cfg.mlp_ratio,
        )
        mri_enc = MRIConditioningEncoder(
            in_channels=cfg.mri_in_channels,
            out_channels=cfg.latent_channels,
            scale_factor=cfg.vae_scale_factor,
        )
        print(f"StandardDiT params: {dit.num_parameters:,}")
        return cls(dit=dit, mri_encoder=mri_enc)
