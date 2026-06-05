"""nnU-Net inference helpers: TTA, per-channel thresholds, checkpoint loading."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from config import data_cfg, nnunet_cfg
from models.nnunet_lite import NNUNetLite

DEFAULT_THRESHOLDS = (0.5, 0.5, 0.5)
ET_THRESHOLDS_PATH = "/checkpoints/et_thresholds.json"


def load_nnunet(ckpt_path: str, device: torch.device) -> NNUNetLite:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"nnU-Net checkpoint not found: {ckpt_path}")

    model = NNUNetLite(
        in_channels=data_cfg.n_modalities,
        out_channels=data_cfg.n_classes,
        features=nnunet_cfg.features,
        dropout=0.0,
        deep_supervision=False,
    ).to(device).eval()

    ckpt = torch.load(ckpt_path, map_location=device)
    result = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    allowed_extra = {"head_ds2.weight", "head_ds2.bias", "head_ds4.weight", "head_ds4.bias"}
    unexpected = set(result.unexpected_keys) - allowed_extra
    if result.missing_keys or unexpected:
        raise RuntimeError(
            f"nnU-Net load failed missing={result.missing_keys} unexpected={sorted(unexpected)}"
        )
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _flip_prob(prob: Tensor, flip_h: bool, flip_v: bool) -> Tensor:
    if flip_h:
        prob = prob.flip(-1)
    if flip_v:
        prob = prob.flip(-2)
    return prob


@torch.no_grad()
def predict_probs(
    model: NNUNetLite,
    image: Tensor,
    tta: bool = False,
) -> Tensor:
    """Return (B, 3, H, W) sigmoid probabilities."""
    if not tta:
        logits = model(image)
        if isinstance(logits, list):
            logits = logits[0]
        return torch.sigmoid(logits)

    acc = None
    n = 0
    for flip_h in (False, True):
        for flip_v in (False, True):
            x = image
            if flip_h:
                x = x.flip(-1)
            if flip_v:
                x = x.flip(-2)
            logits = model(x)
            if isinstance(logits, list):
                logits = logits[0]
            prob = torch.sigmoid(logits)
            prob = _flip_prob(prob, flip_h, flip_v)
            acc = prob if acc is None else acc + prob
            n += 1
    return acc / n


def thresholds_tensor(
    thresholds: tuple[float, float, float] | list[float],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    return torch.tensor(thresholds, device=device, dtype=dtype).view(1, 3, 1, 1)


def prob_to_mask(
    prob: Tensor,
    thresholds: tuple[float, float, float] = DEFAULT_THRESHOLDS,
) -> Tensor:
    thr = thresholds_tensor(thresholds, prob.device, prob.dtype)
    return (prob >= thr).float()


def load_thresholds(path: str = ET_THRESHOLDS_PATH) -> tuple[float, float, float]:
    p = Path(path)
    if not p.exists():
        return DEFAULT_THRESHOLDS
    data = json.loads(p.read_text())
    return (
        float(data.get("wt", 0.5)),
        float(data.get("tc", 0.5)),
        float(data.get("et", data.get("et_threshold", 0.5))),
    )


def save_thresholds(
    thresholds: tuple[float, float, float],
    path: str = ET_THRESHOLDS_PATH,
    metrics: dict | None = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "wt": thresholds[0],
        "tc": thresholds[1],
        "et": thresholds[2],
        "et_threshold": thresholds[2],
    }
    if metrics:
        payload["val_metrics"] = metrics
    p.write_text(json.dumps(payload, indent=2))


def approx_et_surface(coarse_et_prob: Tensor, kernel_size: int = 3) -> Tensor:
    """(B, 1, H, W) surface band from coarse ET binary."""
    coarse_bin = (coarse_et_prob >= 0.5).float()
    pad = kernel_size // 2
    kernel = torch.ones(1, 1, kernel_size, kernel_size, device=coarse_et_prob.device)
    eroded = F.conv2d(coarse_bin, kernel, padding=pad)
    eroded = (eroded == kernel_size ** 2).float()
    return (coarse_bin - eroded).clamp(0.0, 1.0)


def should_refine_roi(
    coarse_et_prob: Tensor,
    hard_slice_threshold: float = 0.75,
    coarse_et_dice: float | None = None,
) -> bool:
    """
    Gate ROI refiner. Uses cached coarse_et_dice when available (eval),
    else heuristics on coarse ET probability (inference).
    """
    if coarse_et_prob.dim() == 3:
        coarse_et_prob = coarse_et_prob.unsqueeze(0)
    if coarse_et_dice is not None:
        if coarse_et_prob[0, 0].sum() <= 0 and coarse_et_dice >= 1.0:
            return False
        return float(coarse_et_dice) < hard_slice_threshold

    et = coarse_et_prob[:, 0]
    if et.max() < 0.25:
        return False
    coarse_bin = (et >= 0.5).float()
    if coarse_bin.sum() == 0:
        return et.max() >= 0.35

    surface = approx_et_surface(et.unsqueeze(1))
    band = et.unsqueeze(1) * surface
    if band.sum() <= 0:
        return coarse_bin.sum() < 800
    uncertain = ((band > 0.35) & (band < 0.65)).float().sum() / surface.sum().clamp(min=1.0)
    small_et = coarse_bin.sum() < 400
    return bool(uncertain > 0.08 or small_et)


def et_bbox(
    coarse_et: Tensor,
    gt_et: Tensor | None,
    margin: int,
    roi_size: int,
    H: int,
    W: int,
) -> tuple[int, int, int, int]:
    """Return y0, x0, y1, x1 crop box clamped to image."""
    masks = [(coarse_et >= 0.5).float()]
    if gt_et is not None:
        masks.append(gt_et.float())
    union = torch.stack(masks).amax(dim=0)
    ys, xs = torch.where(union > 0)
    if len(ys) == 0:
        cy, cx = H // 2, W // 2
        half = roi_size // 2
        y0 = max(0, cy - half)
        x0 = max(0, cx - half)
        y1 = min(H, y0 + roi_size)
        x1 = min(W, x0 + roi_size)
        y0 = max(0, y1 - roi_size)
        x0 = max(0, x1 - roi_size)
        return y0, x0, y1, x1

    y0 = max(0, int(ys.min()) - margin)
    x0 = max(0, int(xs.min()) - margin)
    y1 = min(H, int(ys.max()) + margin + 1)
    x1 = min(W, int(xs.max()) + margin + 1)
    return _clamp_roi_box(y0, x0, y1, x1, roi_size, H, W)


def _clamp_roi_box(
    y0: int, x0: int, y1: int, x1: int, roi_size: int, H: int, W: int
) -> tuple[int, int, int, int]:
    """Return a fixed roi_size x roi_size box (center-crop if larger, pad-shift if smaller)."""
    ch, cw = y1 - y0, x1 - x0
    if ch > roi_size:
        cy = (y0 + y1) // 2
        y0 = cy - roi_size // 2
        y1 = y0 + roi_size
    if cw > roi_size:
        cx = (x0 + x1) // 2
        x0 = cx - roi_size // 2
        x1 = x0 + roi_size
    if y1 - y0 < roi_size:
        pad = roi_size - (y1 - y0)
        y0 = max(0, y0 - pad // 2)
        y1 = y0 + roi_size
    if x1 - x0 < roi_size:
        pad = roi_size - (x1 - x0)
        x0 = max(0, x0 - pad // 2)
        x1 = x0 + roi_size
    y0 = max(0, min(y0, H - roi_size))
    x0 = max(0, min(x0, W - roi_size))
    y1 = y0 + min(roi_size, H)
    x1 = x0 + min(roi_size, W)
    return y0, x0, y1, x1
