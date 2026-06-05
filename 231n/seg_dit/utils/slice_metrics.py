"""Per-slice ET metrics for hard-case weighting and eval."""

import torch
from torch import Tensor


def slice_et_dice(coarse_prob: Tensor, gt_mask: Tensor, eps: float = 1e-6) -> float:
    """Soft coarse ET prob vs binary GT ET. Shapes (3,H,W) or (B,3,H,W)."""
    if coarse_prob.dim() == 4:
        return float(slice_et_dice(coarse_prob[0], gt_mask[0]))
    coarse_et = coarse_prob[2].float()
    gt_et = gt_mask[2].float()
    coarse_bin = (coarse_et >= 0.5).float()
    inter = (coarse_bin * gt_et).sum()
    denom = coarse_bin.sum() + gt_et.sum()
    if denom <= 0:
        return 1.0
    return float((2.0 * inter + eps) / (denom + eps))


def hard_slice_weight(
    coarse_et_dice: float,
    has_et: bool,
    et_weight: float = 5.0,
    power: float = 2.0,
    min_weight: float = 0.05,
) -> float:
    """Upweight slices where nnU-Net ET is wrong; downweight easy/near-perfect."""
    if not has_et:
        return min_weight
    error = max(0.0, 1.0 - float(coarse_et_dice))
    return et_weight * (min_weight + error ** power)
