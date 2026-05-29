"""
utils/viz.py — W&B logging helpers for Seg-DiT training.

Provides:
  - log_seg_images   : Log MRI + GT + prediction overlays to W&B
  - log_metrics_table: Log per-patient metrics as a W&B Table
  - setup_wandb      : Initialize W&B run
"""

import numpy as np
import torch
from typing import Dict, List, Optional

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


SUBREGION_COLORS = {
    "WT": [0.2, 0.6, 1.0],  # blue
    "TC": [1.0, 0.6, 0.0],  # orange
    "ET": [1.0, 0.0, 0.3],  # red
}


def setup_wandb(
    project: str,
    run_name: str,
    config: dict,
    entity: str = "",
) -> Optional[object]:
    if not WANDB_AVAILABLE:
        print("[viz] wandb not installed — skipping W&B logging")
        return None
    run = wandb.init(
        project=project,
        name=run_name,
        entity=entity or None,
        config=config,
    )
    print(f"[viz] W&B run: {run.url}")
    return run


def _mask_overlay(
    image_slice: np.ndarray,     # (H, W) single modality, normalized to [0,1]
    mask_pred: np.ndarray,        # (3, H, W) predicted binary masks
    mask_gt: np.ndarray,          # (3, H, W) GT binary masks
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Create an RGB overlay with GT (transparent fill) and pred (outline).
    Returns (H, W, 3) uint8 array.
    """
    h, w = image_slice.shape
    base = np.stack([image_slice] * 3, axis=-1)   # (H, W, 3) grayscale

    # GT fill (translucent)
    for c, (region, color) in enumerate(SUBREGION_COLORS.items()):
        m = mask_gt[c]
        for ch, col in enumerate(color):
            base[:, :, ch] = np.where(m > 0, base[:, :, ch] * (1 - alpha) + col * alpha, base[:, :, ch])

    # Pred outline (solid border)
    from scipy.ndimage import binary_erosion
    for c, (region, color) in enumerate(SUBREGION_COLORS.items()):
        m = (mask_pred[c] > 0.5)
        border = m & ~binary_erosion(m)
        for ch, col in enumerate(color):
            base[border, ch] = col

    return (base * 255).clip(0, 255).astype(np.uint8)


def log_seg_images(
    step: int,
    mri: torch.Tensor,          # (B, 4, H, W)
    mask_pred: torch.Tensor,    # (B, 3, H, W)
    mask_gt: torch.Tensor,      # (B, 3, H, W)
    n_examples: int = 4,
    tag: str = "val",
) -> None:
    """Log segmentation overlay images to W&B."""
    if not WANDB_AVAILABLE or wandb.run is None:
        return

    B = min(mri.shape[0], n_examples)
    images = []

    mri_np  = mri.detach().cpu().numpy()
    pred_np = mask_pred.detach().cpu().float().numpy()
    gt_np   = mask_gt.detach().cpu().numpy()

    for b in range(B):
        # Use T1ce channel (index 1) — highlights enhancing tumor well
        t1ce = mri_np[b, 1]
        # Normalize to [0,1] for display
        lo, hi = t1ce.min(), t1ce.max()
        t1ce = (t1ce - lo) / (hi - lo + 1e-8)

        overlay = _mask_overlay(t1ce, pred_np[b], gt_np[b])
        caption = f"{tag} sample {b} | blue=WT orange=TC red=ET (fill=GT, border=pred)"
        images.append(wandb.Image(overlay, caption=caption))

    wandb.log({f"{tag}/seg_overlays": images}, step=step)


def log_metrics_table(
    step: int,
    patient_ids: List[str],
    metrics_list: List[Dict[str, float]],
    tag: str = "val",
) -> None:
    """Log per-patient metrics as a W&B Table."""
    if not WANDB_AVAILABLE or wandb.run is None:
        return

    if not metrics_list:
        return

    cols = ["patient"] + list(metrics_list[0].keys())
    table = wandb.Table(columns=cols)
    for pid, m in zip(patient_ids, metrics_list):
        table.add_data(pid, *[m[c] for c in cols[1:]])

    wandb.log({f"{tag}/metrics_table": table}, step=step)
