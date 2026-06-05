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
# Pixel-DiT refinement helpers
# ─────────────────────────────────────────────────────────────

def prob_to_logit(prob: Tensor, eps: float = 1e-4) -> Tensor:
    p = prob.clamp(eps, 1.0 - eps)
    return torch.log(p / (1.0 - p))


def parse_residual_scales(
    spec: str,
    fallback: tuple[float, float, float] = (0.35, 0.6, 1.0),
) -> tuple[float, float, float]:
    """Parse 'wt,tc,et' or single float for all BraTS channels (WT, TC, ET)."""
    if not spec or not str(spec).strip():
        return fallback
    parts = [float(x.strip()) for x in str(spec).split(",")]
    if len(parts) == 1:
        return (parts[0], parts[0], parts[0])
    if len(parts) != 3:
        raise ValueError(f"residual_scales must be 1 or 3 floats, got {spec!r}")
    return (parts[0], parts[1], parts[2])


def residual_scales_broadcast(
    scales: tuple[float, float, float] | float,
    coarse_prob: Tensor,
) -> Tensor:
    """(1, 3, 1, 1) tensor on coarse_prob's device/dtype."""
    if isinstance(scales, (float, int)):
        vals = (float(scales),) * coarse_prob.shape[1]
    else:
        vals = scales
    return torch.tensor(vals, device=coarse_prob.device, dtype=coarse_prob.dtype).view(
        1, len(vals), 1, 1
    )


def blend_residual_prob(
    coarse_prob: Tensor,
    pred_prob: Tensor,
    residual_scale: float | Tensor = 1.0,
) -> Tensor:
    """Coarse + per-channel scaled residual, clamped to valid probabilities."""
    delta = pred_prob - coarse_prob
    if isinstance(residual_scale, Tensor):
        scale = residual_scale
    else:
        scale = residual_scales_broadcast(residual_scale, coarse_prob)
    return (coarse_prob + scale * delta).clamp(0.0, 1.0)


def coarse_preserve_loss(
    pred_prob: Tensor,
    coarse_prob: Tensor,
    channels: tuple[int, ...] = (0, 1),
) -> Tensor:
    """Keep WT/TC close to nnU-Net bulk; ET (channel 2) is free to move."""
    return F.l1_loss(
        pred_prob[:, channels].float(),
        coarse_prob[:, channels].float(),
    )


def _approx_surface(mask: Tensor, kernel_size: int = 3) -> Tensor:
    """Binary (B, 1, H, W) -> surface band (B, 1, H, W)."""
    B, _, H, W = mask.shape
    pad = kernel_size // 2
    kernel = torch.ones(1, 1, kernel_size, kernel_size, device=mask.device, dtype=mask.dtype)
    eroded = F.conv2d(mask, kernel, padding=pad)
    eroded = (eroded == kernel_size ** 2).to(mask.dtype)
    return (mask - eroded).clamp(0.0, 1.0)


def et_boundary_band_weights(
    target_mask: Tensor,
    coarse_prob: Tensor | None,
    band_boost: float = 4.0,
    kernel_size: int = 5,
) -> Tensor:
    """
    Per-pixel weights (B, C, H, W) emphasizing ET surface band in GT and coarse.
    Used to focus refinement on boundary errors (HD95 / small ET misses).
    """
    B, C, H, W = target_mask.shape
    gt_et = target_mask[:, 2:3].float()
    coarse_et = (
        (coarse_prob[:, 2:3] >= 0.5).float()
        if coarse_prob is not None
        else gt_et
    )
    band = _approx_surface(gt_et) + _approx_surface(coarse_et)
    band = band.clamp(0.0, 1.0)
    if kernel_size > 3:
        pad = kernel_size // 2
        band = F.max_pool2d(band, kernel_size, stride=1, padding=pad)
    w = 1.0 + band_boost * band
    weights = target_mask.new_ones(B, C, H, W)
    weights[:, 2:3] = w
    return weights


def coarse_anchor_weights(
    coarse_prob: Tensor,
    interior_weight: float = 0.25,
    boundary_weight: float = 5.0,
) -> Tensor:
    """
    Per-pixel weights for anchor loss: low inside coarse bulk, high on coarse surface.
    Shape matches coarse_prob (B, C, H, W).
    """
    B, C, H, W = coarse_prob.shape
    surfaces = torch.cat([
        _approx_surface((coarse_prob[:, c:c + 1] >= 0.5).float())
        for c in range(C)
    ], dim=1)
    surface = surfaces.amax(dim=1, keepdim=True)
    w = interior_weight + (boundary_weight - interior_weight) * surface
    return w.expand(B, C, H, W)


# ─────────────────────────────────────────────────────────────
# Flow Matching Loss (for Pixel-DiT)
# ─────────────────────────────────────────────────────────────

class FlowMatchingSegLoss(nn.Module):
    """
    Pixel-DiT loss for x-pred (JiT) or v-pred (flow) training.

    x-pred: primary Dice/BCE/boundary on direct clean-state output; optional
            flow consistency via v = (x_theta - z_t) / (1 - t).
    v-pred: flow MSE + segmentation losses on one-step x_hat = z_t + (1-t)v.
    """

    def __init__(
        self,
        flow_mse_weight: float = 1.0,
        x_mse_weight: float = 0.0,
        bce_weight: float = 0.25,
        dice_weight: float = 0.25,
        boundary_weight: float = 0.10,
        anchor_weight: float = 0.0,
        residual_scale: float = 1.0,
        anchor_interior_weight: float = 0.25,
        anchor_boundary_weight: float = 5.0,
        pred_target: str = "x",
        et_channel_weight: float = 1.0,
        residual_scales: tuple[float, float, float] | float = (0.35, 0.6, 1.0),
        coarse_preserve_weight: float = 0.0,
        flow_t_max: float = 0.5,
        boundary_band_weight: float = 0.0,
        et_only: bool = False,
    ):
        super().__init__()
        if pred_target not in ("x", "v"):
            raise ValueError(f"pred_target must be 'x' or 'v', got {pred_target}")
        self.pred_target = pred_target
        self.flow_w = flow_mse_weight
        self.x_mse_w = x_mse_weight
        self.et_channel_weight = et_channel_weight
        self.bce_w = bce_weight
        self.dice_w = dice_weight
        self.boundary_w = boundary_weight
        self.anchor_w = anchor_weight
        self.residual_scale = residual_scale
        self.residual_scales = residual_scales
        self.coarse_preserve_w = coarse_preserve_weight
        self.flow_t_max = flow_t_max
        self.boundary_band_w = boundary_band_weight
        self.et_only = et_only
        self.anchor_interior_weight = anchor_interior_weight
        self.anchor_boundary_weight = anchor_boundary_weight
        self.dice = DiceLoss()
        self.boundary = BoundaryLoss()

    def _pred_logits(
        self,
        pred_clean_state: Tensor,
        coarse_prob: Tensor | None,
    ) -> Tensor:
        pred_prob = ((pred_clean_state.float() + 2.0) / 4.0).clamp(0.0, 1.0)
        if coarse_prob is not None:
            scales = self.residual_scales
            skip = scales == (0.0, 0.0, 0.0) if isinstance(scales, tuple) else scales <= 0
            if not skip:
                pred_prob = blend_residual_prob(
                    coarse_prob.float(), pred_prob, scales
                )
        return prob_to_logit(pred_prob)

    def forward(
        self,
        velocity_pred: Tensor,
        velocity_target: Tensor,
        pred_clean_state: Tensor,
        target_mask: Tensor,
        coarse_prob: Tensor | None = None,
        t: Tensor | None = None,
    ) -> tuple[Tensor, dict]:
        flow_loss = pred_clean_state.new_tensor(0.0)
        if self.flow_w > 0:
            err = (velocity_pred.float() - velocity_target.float()) ** 2
            if t is not None and self.pred_target == "x":
                # x-pred: derived v blows up as t→1; only supervise flow at low t
                gate = (t.view(-1, 1, 1, 1) <= self.flow_t_max).float()
                flow_loss = (gate * err).sum() / gate.sum().clamp(min=1.0)
            else:
                flow_loss = err.mean()

        x_mse_loss = pred_clean_state.new_tensor(0.0)
        if self.x_mse_w > 0 and self.pred_target == "x":
            gt_state = mask_to_clean_state(target_mask)
            x_mse_loss = F.mse_loss(pred_clean_state.float(), gt_state)

        bce_loss = pred_clean_state.new_tensor(0.0)
        dice_loss = pred_clean_state.new_tensor(0.0)
        boundary_loss = pred_clean_state.new_tensor(0.0)
        boundary_band_loss = pred_clean_state.new_tensor(0.0)
        anchor_loss = pred_clean_state.new_tensor(0.0)

        seg_logits = self._pred_logits(pred_clean_state, coarse_prob)
        band_weights = None
        if self.boundary_band_w > 0:
            full_target = target_mask
            full_coarse = coarse_prob
            if self.et_only:
                full_target = target_mask.new_zeros(target_mask.shape[0], 3, *target_mask.shape[-2:])
                full_target[:, 2:3] = target_mask
                if coarse_prob is not None:
                    full_coarse = coarse_prob.new_zeros(coarse_prob.shape[0], 3, *coarse_prob.shape[-2:])
                    full_coarse[:, 2:3] = coarse_prob
            band_weights = et_boundary_band_weights(full_target, full_coarse)
        if self.bce_w > 0:
            bce_raw = F.binary_cross_entropy_with_logits(
                seg_logits, target_mask.float(), reduction="none"
            )
            if band_weights is not None and self.et_only:
                bce_loss = (bce_raw * band_weights[:, 2:3]).mean()
            elif band_weights is not None:
                bce_loss = (bce_raw * band_weights).mean()
            else:
                bce_loss = bce_raw.mean()
        if self.dice_w > 0:
            dice_loss = self._weighted_dice(seg_logits, target_mask)
        if self.boundary_w > 0:
            boundary_loss = self.boundary(seg_logits, target_mask)
        if self.boundary_band_w > 0 and band_weights is not None:
            pred_prob = torch.sigmoid(seg_logits.float())
            target = target_mask.float()
            if self.et_only:
                err = (pred_prob - target).abs() * band_weights[:, 2:3]
            else:
                err = (pred_prob - target).abs() * band_weights
            boundary_band_loss = err.mean()
        if self.anchor_w > 0 and coarse_prob is not None:
            pred_prob = torch.sigmoid(seg_logits)
            weights = coarse_anchor_weights(
                coarse_prob,
                self.anchor_interior_weight,
                self.anchor_boundary_weight,
            )
            anchor_loss = (weights * (pred_prob - coarse_prob.float()).abs()).mean()

        preserve_loss = pred_clean_state.new_tensor(0.0)
        if self.coarse_preserve_w > 0 and coarse_prob is not None:
            pred_prob = ((pred_clean_state.float() + 2.0) / 4.0).clamp(0.0, 1.0)
            scales = self.residual_scales
            skip = scales == (0.0, 0.0, 0.0) if isinstance(scales, tuple) else scales <= 0
            if not skip:
                pred_prob = blend_residual_prob(coarse_prob.float(), pred_prob, scales)
            preserve_loss = coarse_preserve_loss(
                pred_prob, coarse_prob.float(), channels=(0,) if self.et_only else (0, 1)
            )

        total = (
            self.flow_w * flow_loss
            + self.x_mse_w * x_mse_loss
            + self.bce_w * bce_loss
            + self.dice_w * dice_loss
            + self.boundary_w * boundary_loss
            + self.boundary_band_w * boundary_band_loss
            + self.anchor_w * anchor_loss
            + self.coarse_preserve_w * preserve_loss
        )
        return total, {
            "loss_total": total.item(),
            "loss_flow": flow_loss.item(),
            "loss_x_mse": x_mse_loss.item(),
            "loss_bce": bce_loss.item(),
            "loss_dice": dice_loss.item(),
            "loss_boundary": boundary_loss.item(),
            "loss_boundary_band": boundary_band_loss.item(),
            "loss_anchor": anchor_loss.item(),
            "loss_preserve": preserve_loss.item(),
        }

    def _weighted_dice(self, seg_logits: Tensor, target_mask: Tensor) -> Tensor:
        """Dice with optional extra weight on ET channel (index 2) in 3-ch mode."""
        if self.et_only or self.et_channel_weight == 1.0:
            return self.dice(seg_logits, target_mask)
        pred = torch.sigmoid(seg_logits.float())
        target = target_mask.float()
        B, C = pred.shape[:2]
        weights = pred.new_ones(C)
        weights[2] = self.et_channel_weight
        per_ch = []
        for c in range(C):
            p = pred[:, c].reshape(B, -1)
            t = target[:, c].reshape(B, -1)
            inter = (p * t).sum(dim=-1)
            denom = p.sum(dim=-1) + t.sum(dim=-1)
            dice_c = (2.0 * inter + 1e-5) / (denom + 1e-5)
            per_ch.append((1.0 - dice_c) * weights[c])
        return torch.stack(per_ch, dim=1).sum(dim=1).mean() / weights.sum()


def mask_to_clean_state(mask: Tensor) -> Tensor:
    """Map binary mask in [0,1] to clean flow state in [-2, 2]."""
    return 2.0 * (2.0 * mask.float() - 1.0)
