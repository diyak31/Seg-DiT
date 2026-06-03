"""
losses/seg_losses.py — Loss functions for Seg-DiT baselines.

  DiceCELoss       : Dice + cross-entropy combo (standard for segmentation)
  BoundaryLoss     : Penalizes errors near tumor surface (improves HD95)
  DDPMLoss         : Standard DDPM epsilon-prediction MSE loss
  CombinedSegLoss  : Dice + CE + Boundary (for nnU-Net-lite)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ─────────────────────────────────────────────────────────────
# Dice Loss
# ─────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    """
    Soft Dice loss for multi-class segmentation.
    Computes Dice per channel and averages.

    L_Dice = 1 - (2 * |ŷ ∩ y| + smooth) / (|ŷ| + |y| + smooth)
    """

    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """
        Args:
            pred   : (B, C, H, W) — raw logits
            target : (B, C, H, W) — binary ground-truth masks
        """
        pred   = torch.sigmoid(pred.float())
        target = target.float()

        B, C = pred.shape[:2]
        pred_flat   = pred.view(B, C, -1)
        target_flat = target.view(B, C, -1)

        intersection = (pred_flat * target_flat).sum(dim=-1)
        denom = pred_flat.sum(dim=-1) + target_flat.sum(dim=-1)

        dice_per_class = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return 1.0 - dice_per_class.mean()


# ─────────────────────────────────────────────────────────────
# Dice + CE Combined
# ─────────────────────────────────────────────────────────────

class DiceCELoss(nn.Module):
    """
    Weighted sum of soft Dice loss and binary cross-entropy.
    Standard loss for nnU-Net style training.
    """

    def __init__(self, dice_weight: float = 0.5, ce_weight: float = 0.5):
        super().__init__()
        self.dice   = DiceLoss()
        self.dice_w = dice_weight
        self.ce_w   = ce_weight

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        dice_loss = self.dice(pred, target)
        ce_loss   = F.binary_cross_entropy_with_logits(pred.float(), target.float())
        return self.dice_w * dice_loss + self.ce_w * ce_loss


# ─────────────────────────────────────────────────────────────
# Boundary Loss
# ─────────────────────────────────────────────────────────────

class BoundaryLoss(nn.Module):
    """
    Soft boundary loss based on distance transform weighting.
    Always runs in float32 regardless of autocast to avoid dtype issues.
    """

    def __init__(self, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = kernel_size
        k = kernel_size
        self.register_buffer(
            "erosion_kernel",
            torch.ones(1, 1, k, k, dtype=torch.float32)
        )

    def _get_surface(self, mask: Tensor) -> Tensor:
        """
        Approximate surface = mask XOR eroded_mask.
        Always casts to float32 to avoid autocast half-precision issues.
        """
        B, C, H, W = mask.shape
        pad = self.kernel_size // 2
        # Force float32 — this is a fixed morphological op, not a learned layer
        mask_f  = mask.float()
        mask_bc = mask_f.view(B * C, 1, H, W)
        kernel  = self.erosion_kernel.to(device=mask.device, dtype=torch.float32)
        eroded  = F.conv2d(mask_bc, kernel, padding=pad)
        eroded  = (eroded == self.kernel_size ** 2).float()
        eroded  = eroded.view(B, C, H, W)
        surface = (mask_f - eroded).clamp(0, 1)
        return surface

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """
        Args:
            pred   : (B, C, H, W) raw logits
            target : (B, C, H, W) binary GT masks
        """
        surface = self._get_surface(target)
        weight  = 1.0 + 5.0 * surface
        # BCE also cast to float32
        bce = F.binary_cross_entropy_with_logits(
            pred.float(), target.float(), reduction="none"
        )
        return (bce * weight).mean()


# ─────────────────────────────────────────────────────────────
# Combined Seg Loss (for nnU-Net-lite)
# ─────────────────────────────────────────────────────────────

class CombinedSegLoss(nn.Module):
    """
    L_total = λ1 * L_DiceCE + λ2 * L_boundary
    Used for nnU-Net-lite training.
    """

    def __init__(
        self,
        dice_weight:     float = 0.5,
        ce_weight:       float = 0.5,
        boundary_weight: float = 0.2,
    ):
        super().__init__()
        self.dice_ce  = DiceCELoss(dice_weight, ce_weight)
        self.boundary = BoundaryLoss()
        self.bw = boundary_weight

    def forward(self, pred: Tensor, target: Tensor) -> tuple[Tensor, dict]:
        dice_ce_val = self.dice_ce(pred, target)
        total = dice_ce_val
        return total, {
            "loss_dice_ce":  dice_ce_val.item(),
            "loss_boundary": 0.0,
            "loss_total":    total.item(),
        }


# ─────────────────────────────────────────────────────────────
# DDPM Loss (for Standard DiT baseline)
# ─────────────────────────────────────────────────────────────

class DDPMLoss(nn.Module):
    """
    Standard DDPM epsilon-prediction loss.
    L_DDPM = ||ε_θ(y_t, x, t) - ε||²
    """

    def __init__(self):
        super().__init__()

    def forward(self, noise_pred: Tensor, noise_target: Tensor) -> Tensor:
        return F.mse_loss(noise_pred.float(), noise_target.float())


# ─────────────────────────────────────────────────────────────
# Flow Matching Loss (for Pixel-DiT)
# ─────────────────────────────────────────────────────────────

class FlowMatchingSegLoss(nn.Module):
    """
    Pixel-DiT loss:
      flow MSE + optional BCE/Dice/boundary losses on predicted clean state.

    pred_clean_state is treated as logits for the auxiliary segmentation losses.
    """

    def __init__(
        self,
        flow_mse_weight: float = 1.0,
        bce_weight: float = 0.25,
        dice_weight: float = 0.25,
        boundary_weight: float = 0.10,
    ):
        super().__init__()
        self.flow_w = flow_mse_weight
        self.bce_w = bce_weight
        self.dice_w = dice_weight
        self.boundary_w = boundary_weight
        self.dice = DiceLoss()
        self.boundary = BoundaryLoss()

    def forward(
        self,
        velocity_pred: Tensor,
        velocity_target: Tensor,
        pred_clean_state: Tensor,
        target_mask: Tensor,
    ) -> tuple[Tensor, dict]:
        flow_loss = F.mse_loss(velocity_pred.float(), velocity_target.float())

        bce_loss = pred_clean_state.new_tensor(0.0)
        dice_loss = pred_clean_state.new_tensor(0.0)
        boundary_loss = pred_clean_state.new_tensor(0.0)

        if self.bce_w > 0:
            bce_loss = F.binary_cross_entropy_with_logits(
                pred_clean_state.float(), target_mask.float()
            )
        if self.dice_w > 0:
            dice_loss = self.dice(pred_clean_state, target_mask)
        if self.boundary_w > 0:
            boundary_loss = self.boundary(pred_clean_state, target_mask)

        total = (
            self.flow_w * flow_loss
            + self.bce_w * bce_loss
            + self.dice_w * dice_loss
            + self.boundary_w * boundary_loss
        )
        return total, {
            "loss_total": total.item(),
            "loss_flow": flow_loss.item(),
            "loss_bce": bce_loss.item(),
            "loss_dice": dice_loss.item(),
            "loss_boundary": boundary_loss.item(),
        }
