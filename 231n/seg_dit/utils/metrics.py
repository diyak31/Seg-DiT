"""
utils/metrics.py — Segmentation evaluation metrics.

  dice_score        : Dice coefficient per subregion
  hausdorff_95      : 95th percentile Hausdorff distance (HD95)
  surface_dice      : Surface Dice at tolerance τ (default 1mm)
  compute_all_metrics : Batch wrapper returning a dict

All functions operate on binary numpy arrays or torch tensors.
Shape mismatches between pred and target are handled by resizing
pred to match target (handles deep supervision output size differences).
"""

import numpy as np
import torch
from scipy.ndimage import binary_erosion
from typing import Dict, Union


Array = Union[np.ndarray, torch.Tensor]

SUBREGIONS = ["WT", "TC", "ET"]


def _to_numpy(x: Array) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _threshold(pred: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (pred >= threshold).astype(bool)


def _align_shapes(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Resize pred to match target shape if they differ (nearest-neighbor)."""
    if pred.shape == target.shape:
        return pred
    from skimage.transform import resize
    return resize(pred.astype(float), target.shape, order=0, anti_aliasing=False) >= 0.5


# ─────────────────────────────────────────────────────────────
# Dice
# ─────────────────────────────────────────────────────────────

def dice_score(
    pred: Array,
    target: Array,
    threshold: float = 0.5,
    smooth: float = 1e-6,
) -> float:
    """Dice coefficient for a single binary channel."""
    pred   = _threshold(_to_numpy(pred), threshold)
    target = _to_numpy(target).astype(bool)
    pred   = _align_shapes(pred, target)
    intersection = (pred & target).sum()
    denom = pred.sum() + target.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * intersection / (denom + smooth))


# ─────────────────────────────────────────────────────────────
# HD95
# ─────────────────────────────────────────────────────────────

def _surface_points(binary_mask: np.ndarray) -> np.ndarray:
    """Extract surface voxels. Returns (N, ndim) coordinate array."""
    eroded  = binary_erosion(binary_mask)
    surface = binary_mask & ~eroded
    return np.argwhere(surface)


def hausdorff_95(
    pred: Array,
    target: Array,
    threshold: float = 0.5,
) -> float:
    """95th percentile Hausdorff distance. Returns 100.0 if either mask empty."""
    pred   = _threshold(_to_numpy(pred), threshold)
    target = _to_numpy(target).astype(bool)
    pred   = _align_shapes(pred, target)

    if pred.sum() == 0 or target.sum() == 0:
        return 100.0

    pts_pred   = _surface_points(pred).astype(float)
    pts_target = _surface_points(target).astype(float)

    if len(pts_pred) == 0 or len(pts_target) == 0:
        return 100.0

    from scipy.spatial import KDTree
    dist_pt, _ = KDTree(pts_target).query(pts_pred)
    dist_tp, _ = KDTree(pts_pred).query(pts_target)

    return float(np.percentile(np.concatenate([dist_pt, dist_tp]), 95))


# ─────────────────────────────────────────────────────────────
# Surface Dice
# ─────────────────────────────────────────────────────────────

def surface_dice(
    pred: Array,
    target: Array,
    tolerance_mm: float = 1.0,
    threshold: float = 0.5,
) -> float:
    """Surface Dice at tolerance τ mm."""
    pred   = _threshold(_to_numpy(pred), threshold)
    target = _to_numpy(target).astype(bool)
    pred   = _align_shapes(pred, target)

    if pred.sum() == 0 and target.sum() == 0:
        return 1.0
    if pred.sum() == 0 or target.sum() == 0:
        return 0.0

    pts_pred   = _surface_points(pred).astype(float)
    pts_target = _surface_points(target).astype(float)

    if len(pts_pred) == 0 or len(pts_target) == 0:
        return 0.0

    from scipy.spatial import KDTree
    dist_pt, _ = KDTree(pts_target).query(pts_pred)
    dist_tp, _ = KDTree(pts_pred).query(pts_target)

    within_pred   = (dist_pt <= tolerance_mm).sum()
    within_target = (dist_tp <= tolerance_mm).sum()

    return float((within_pred + within_target) / (len(pts_pred) + len(pts_target)))


# ─────────────────────────────────────────────────────────────
# Batch wrapper
# ─────────────────────────────────────────────────────────────

def compute_all_metrics(
    pred: Array,
    target: Array,
    threshold: float = 0.5,
    surface_dice_tol: float = 1.0,
) -> Dict[str, float]:
    """
    Compute Dice, HD95, Surface Dice for all 3 subregions (WT, TC, ET).

    Args:
        pred   : (3, H, W) or (B, 3, H, W)
        target : (3, H, W) or (B, 3, H, W)

    Returns dict with keys: Dice_WT, Dice_TC, Dice_ET,
                             HD95_WT, HD95_TC, HD95_ET,
                             SurfDice_WT, SurfDice_TC, SurfDice_ET
    """
    pred   = _to_numpy(pred)
    target = _to_numpy(target)

    if pred.ndim == 3:
        pred   = pred[None]
        target = target[None]

    B, C = pred.shape[:2]
    assert C == 3, f"Expected 3 channels (WT, TC, ET), got {C}"

    results: Dict[str, list] = {
        **{f"Dice_{r}":     [] for r in SUBREGIONS},
        **{f"HD95_{r}":     [] for r in SUBREGIONS},
        **{f"SurfDice_{r}": [] for r in SUBREGIONS},
    }

    for b in range(B):
        for c, region in enumerate(SUBREGIONS):
            p = pred[b, c]
            t = target[b, c]
            results[f"Dice_{region}"].append(dice_score(p, t, threshold))
            results[f"HD95_{region}"].append(hausdorff_95(p, t, threshold))
            results[f"SurfDice_{region}"].append(surface_dice(p, t, surface_dice_tol, threshold))

    return {k: float(np.mean(v)) for k, v in results.items()}


def metrics_summary(metrics: Dict[str, float]) -> str:
    """Pretty-print metrics dict to a single line."""
    parts = []
    for r in SUBREGIONS:
        d  = metrics.get(f"Dice_{r}",     0.0)
        h  = metrics.get(f"HD95_{r}",     99.0)
        sd = metrics.get(f"SurfDice_{r}", 0.0)
        parts.append(f"{r}: Dice={d:.3f} HD95={h:.1f}mm SD={sd:.3f}")
    return " | ".join(parts)