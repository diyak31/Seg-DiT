"""
scripts/train_pixel_dit.py - Train/evaluate the Pixel-DiT MVP.

Pixel-DiT refines WT/TC/ET masks directly in 2D pixel space using flow
matching, conditioned on MRI slices and cached nnU-Net coarse probabilities.
"""

import os
import sys
import argparse
import math
import time
from copy import deepcopy
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

try:
    import wandb
    WANDB = True
except ImportError:
    WANDB = False

from config import data_cfg, dit_cfg, pixel_dit_cfg

ET_SLICE = slice(2, 3)
from data.dataset import get_pixel_refinement_dataloaders
from losses.seg_losses import (
    FlowMatchingSegLoss,
    blend_residual_prob,
    parse_residual_scales,
)
from models.pixel_dit import PixelDiT
from utils.coarse_cache import assert_coarse_cache_matches_ckpt
from utils.metrics import compute_all_metrics, metrics_summary
from utils.viz import setup_wandb, log_seg_images


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for ema_p, model_p in zip(self.shadow.parameters(), model.parameters()):
            ema_p.mul_(self.decay).add_(model_p.data, alpha=1 - self.decay)

    def get_model(self) -> nn.Module:
        return self.shadow


def parse_args():
    p = argparse.ArgumentParser(description="Train Pixel-DiT MVP")
    p.add_argument("--data_dir", type=str, default="/data")
    p.add_argument("--slice_dir", type=str, default="/checkpoints/slices")
    p.add_argument("--coarse_cache", type=str, default="/checkpoints/coarse_cache")
    p.add_argument("--ckpt_dir", type=str, default="/checkpoints")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=pixel_dit_cfg.lr)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers", type=int, default=data_cfg.num_workers)
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="seg-dit-pixel")
    p.add_argument("--cache_split", type=str, default=None)

    p.add_argument(
        "--refine_mode",
        type=str,
        default=pixel_dit_cfg.refine_mode,
        choices=("et_only", "all"),
        help="et_only: 1-ch ET head, WT/TC hard-copied from coarse; all: legacy 3-ch refiner",
    )
    p.add_argument(
        "--et_residual_scale",
        type=float,
        default=pixel_dit_cfg.et_residual_scale,
        help="ET-only: refined_ET = coarse_ET + scale * (model_ET - coarse_ET)",
    )
    p.add_argument(
        "--flow_path",
        type=str,
        default=pixel_dit_cfg.flow_path,
        choices=("coarse_to_gt", "noise_to_gt"),
        help="coarse_to_gt: residual refinement from nnU-Net; noise_to_gt: legacy generative path",
    )
    p.add_argument(
        "--pred_target",
        type=str,
        default=pixel_dit_cfg.pred_target,
        choices=("x", "v"),
        help="x: JiT direct clean-mask prediction; v: legacy velocity prediction",
    )
    p.add_argument("--flow_weight", type=float, default=pixel_dit_cfg.flow_weight)
    p.add_argument("--flow_t_max", type=float, default=pixel_dit_cfg.flow_t_max,
                   help="For x-pred: flow loss only when t <= this (avoids 1/(1-t) blowup)")
    p.add_argument("--x_mse_weight", type=float, default=pixel_dit_cfg.x_mse_weight)
    p.add_argument("--coarse_preserve_weight", type=float, default=pixel_dit_cfg.coarse_preserve_weight)
    p.add_argument("--et_channel_weight", type=float, default=pixel_dit_cfg.et_channel_weight)
    p.add_argument("--bce_weight", type=float, default=pixel_dit_cfg.bce_weight)
    p.add_argument("--dice_weight", type=float, default=pixel_dit_cfg.dice_weight)
    p.add_argument("--boundary_weight", type=float, default=pixel_dit_cfg.boundary_weight)
    p.add_argument("--anchor_weight", type=float, default=pixel_dit_cfg.anchor_weight)
    p.add_argument("--anchor_interior_weight", type=float, default=pixel_dit_cfg.anchor_interior_weight)
    p.add_argument("--anchor_boundary_weight", type=float, default=pixel_dit_cfg.anchor_boundary_weight)
    p.add_argument("--coarse_t_max", type=float, default=pixel_dit_cfg.coarse_t_max,
                   help="For coarse_to_gt: if <1, cap t (weak edits); 1.0 = full coarse→GT path")
    p.add_argument(
        "--min_refine_dice_et",
        type=float,
        default=pixel_dit_cfg.min_refine_dice_et,
        help="Min val ET Dice gain vs coarse to save pixel_dit_best.pth",
    )
    p.add_argument(
        "--residual_scales",
        type=str,
        default=pixel_dit_cfg.residual_scales,
        help="WT,TC,ET blend scales e.g. 0.35,0.6,1.0 — small WT keeps nnU-Net bulk",
    )
    p.add_argument(
        "--residual_scale",
        type=float,
        default=pixel_dit_cfg.residual_scale,
        help="If set, overrides all channels in --residual_scales",
    )
    p.add_argument(
        "--max_wt_dice_drop",
        type=float,
        default=pixel_dit_cfg.max_wt_dice_drop,
        help="Max allowed WT Dice drop vs coarse when saving best ckpt",
    )

    p.add_argument("--patch_size", type=int, default=pixel_dit_cfg.patch_size)
    p.add_argument("--hidden_size", type=int, default=pixel_dit_cfg.hidden_size)
    p.add_argument("--depth", type=int, default=pixel_dit_cfg.depth)
    p.add_argument("--num_heads", type=int, default=pixel_dit_cfg.num_heads)

    p.add_argument("--grad_clip", type=float, default=pixel_dit_cfg.grad_clip)
    p.add_argument("--ema_decay", type=float, default=pixel_dit_cfg.ema_decay)
    p.add_argument("--num_inference_steps", type=int, default=pixel_dit_cfg.num_inference_steps)
    p.add_argument(
        "--mask_threshold",
        type=float,
        default=pixel_dit_cfg.mask_threshold,
        help="Probability threshold after mapping clean state back to [0, 1]",
    )
    p.add_argument("--pred_threshold", type=float, default=None,
                   help="Deprecated alias for --mask_threshold")
    p.add_argument("--low_t_prob", type=float, default=pixel_dit_cfg.low_t_prob)
    p.add_argument("--low_t_max", type=float, default=pixel_dit_cfg.low_t_max)
    p.add_argument(
        "--t_train_max",
        type=float,
        default=pixel_dit_cfg.t_train_max,
        help="Cap training t to [t_min, t_train_max] for JiT 1-step alignment (0=off)",
    )
    p.add_argument("--hard_slice_power", type=float, default=pixel_dit_cfg.hard_slice_power)
    p.add_argument("--hard_slice_min_weight", type=float, default=pixel_dit_cfg.hard_slice_min_weight)
    p.add_argument(
        "--hard_slice_eval_threshold",
        type=float,
        default=pixel_dit_cfg.hard_slice_eval_threshold,
        help="Report val metrics on slices with coarse ET Dice below this",
    )
    p.add_argument("--boundary_band_weight", type=float, default=pixel_dit_cfg.boundary_band_weight)
    p.add_argument("--mri_channels", type=int, default=pixel_dit_cfg.mri_channels)
    p.add_argument(
        "--ckpt_tag",
        type=str,
        default=pixel_dit_cfg.ckpt_tag,
        help="Checkpoint suffix e.g. v2 -> pixel_dit_et_v2_best.pth; empty = legacy names",
    )
    p.add_argument(
        "--et_infer_threshold",
        type=float,
        default=pixel_dit_cfg.et_infer_threshold,
        help="Optional ET-only binarization threshold (defaults to --mask_threshold)",
    )
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument(
        "--val_max_batches",
        type=int,
        default=pixel_dit_cfg.val_max_batches,
        help="Val batches per eval epoch (-1 = full val, same as verify_coarse)",
    )
    p.add_argument("--et_weight", type=float, default=pixel_dit_cfg.et_weight)
    p.add_argument("--coarse_dropout_prob", type=float, default=pixel_dit_cfg.coarse_dropout_prob)
    p.add_argument("--coarse_morph_prob", type=float, default=pixel_dit_cfg.coarse_morph_prob)

    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--pixel_ckpt", type=str, default=None)
    p.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Resume training from a saved checkpoint (e.g. pixel_dit_best.pth)",
    )
    p.add_argument("--eval_split", type=str, default="val", choices=("val", "test"))
    p.add_argument(
        "--nnunet_ckpt",
        type=str,
        default=pixel_dit_cfg.nnunet_ckpt,
        help="nnU-Net checkpoint used to build coarse_cache (must match nnunet_source.json)",
    )
    p.add_argument(
        "--min_coarse_et_dice",
        type=float,
        default=pixel_dit_cfg.min_coarse_et_dice,
        help="Abort if cached coarse val Dice_ET is below this (stale/wrong cache guard)",
    )
    p.add_argument(
        "--coarse_verify_max_batches",
        type=int,
        default=-1,
        help="Val batches for coarse teacher check (-1 = full val set)",
    )
    p.add_argument(
        "--skip_coarse_verify",
        action="store_true",
        help="Skip nnunet_source + coarse Dice_ET checks (not recommended)",
    )
    p.add_argument(
        "--verify_coarse_only",
        action="store_true",
        help="Run coarse teacher checks on val and exit (no Pixel-DiT training)",
    )
    return p.parse_args()


def autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda")
    return nullcontext()


def is_et_only(args) -> bool:
    return args.refine_mode == "et_only"


def model_mask_channels(args) -> int:
    return 1 if is_et_only(args) else 3


def flow_tensors(
    mask: torch.Tensor,
    coarse_prob: torch.Tensor,
    args,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bridge tensors for flow matching (ET-only uses channel 2)."""
    if is_et_only(args):
        return mask[:, ET_SLICE], coarse_prob[:, ET_SLICE]
    return mask, coarse_prob


def loss_coarse_tensor(coarse_prob: torch.Tensor, args) -> torch.Tensor:
    if is_et_only(args):
        return coarse_prob[:, ET_SLICE]
    return coarse_prob


def ckpt_stem(args) -> str:
    base = "pixel_dit_et" if is_et_only(args) else "pixel_dit"
    tag = (getattr(args, "ckpt_tag", None) or "").strip()
    return f"{base}_{tag}" if tag else base


def ckpt_path(args, name: str) -> str:
    return f"{args.ckpt_dir}/{ckpt_stem(args)}_{name}.pth"


def resolve_residual_blend(args) -> float | tuple[float, float, float]:
    if is_et_only(args):
        if args.residual_scale is not None:
            return float(args.residual_scale)
        return float(args.et_residual_scale)
    return resolve_residual_scales(args)


def merge_et_refinement(
    coarse_prob: torch.Tensor,
    et_pred_prob: torch.Tensor,
    et_residual_scale: float,
    mask_threshold: float,
    et_threshold: float | None = None,
) -> torch.Tensor:
    """Hard-copy WT/TC from coarse; blend ET channel only."""
    out_prob = coarse_prob.clone()
    et_blended = blend_residual_prob(
        coarse_prob[:, ET_SLICE], et_pred_prob, et_residual_scale
    )
    out_prob[:, ET_SLICE] = et_blended
    et_thr = mask_threshold if et_threshold is None else et_threshold
    binary = (out_prob >= mask_threshold).float()
    binary[:, ET_SLICE] = (out_prob[:, ET_SLICE] >= et_thr).float()
    binary[:, 0:2] = (coarse_prob[:, 0:2] >= mask_threshold).float()
    return binary


def mask_to_clean_state(mask: torch.Tensor) -> torch.Tensor:
    return 2.0 * (2.0 * mask.float() - 1.0)


def clean_state_to_prob(state: torch.Tensor) -> torch.Tensor:
    return ((state.float() + 2.0) / 4.0).clamp(0.0, 1.0)


def clean_state_to_mask(state: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    return (clean_state_to_prob(state) >= threshold).float()


def _sample_time(
    batch_size: int,
    device: torch.device,
    t_min: float = 0.001,
    low_t_prob: float = 0.0,
    low_t_max: float = 0.25,
) -> torch.Tensor:
    if low_t_prob > 0:
        if not 0.0 <= low_t_prob <= 1.0:
            raise ValueError(f"low_t_prob must be in [0, 1], got {low_t_prob}")
        if not t_min < low_t_max < 1.0:
            raise ValueError(f"low_t_max must be in ({t_min}, 1), got {low_t_max}")
        low_t = torch.rand(batch_size, device=device) * (low_t_max - t_min) + t_min
        high_t = torch.rand(batch_size, device=device) * (1.0 - low_t_max) + low_t_max
        return torch.where(torch.rand(batch_size, device=device) < low_t_prob, low_t, high_t)
    return torch.rand(batch_size, device=device) * (1.0 - t_min) + t_min


def sample_flow_inputs_noise(
    mask: torch.Tensor,
    t_min: float = 0.001,
    low_t_prob: float = 0.0,
    low_t_max: float = 0.25,
):
    """Legacy path: interpolate from Gaussian noise to GT clean state."""
    clean_state = mask_to_clean_state(mask)
    noise = torch.randn_like(clean_state)
    B = mask.shape[0]
    t = _sample_time(B, mask.device, t_min, low_t_prob, low_t_max)
    t_view = t.view(B, 1, 1, 1)
    x_t = (1.0 - t_view) * noise + t_view * clean_state
    velocity_target = clean_state - noise
    return x_t, velocity_target, t


def sample_flow_inputs_coarse(
    mask: torch.Tensor,
    coarse_prob: torch.Tensor,
    t_min: float = 0.001,
    low_t_prob: float = 0.0,
    low_t_max: float = 0.25,
    coarse_t_max: float | None = None,
    t_train_max: float | None = None,
):
    """Residual path: interpolate from coarse nnU-Net state to GT."""
    clean_state = mask_to_clean_state(mask)
    coarse_state = mask_to_clean_state(coarse_prob)
    B = mask.shape[0]
    if t_train_max is not None and t_train_max > 0:
        if not t_min < t_train_max:
            raise ValueError(f"t_train_max must be > t_min, got {t_train_max}")
        t = torch.rand(B, device=mask.device) * (t_train_max - t_min) + t_min
    elif coarse_t_max is not None and coarse_t_max < 1.0:
        if not t_min < coarse_t_max:
            raise ValueError(f"coarse_t_max must be > t_min, got {coarse_t_max}")
        t = torch.rand(B, device=mask.device) * (coarse_t_max - t_min) + t_min
    else:
        t = _sample_time(B, mask.device, t_min, low_t_prob, low_t_max)
    t_view = t.view(B, 1, 1, 1)
    x_t = (1.0 - t_view) * coarse_state + t_view * clean_state
    velocity_target = clean_state - coarse_state
    return x_t, velocity_target, t


def sample_flow_inputs(
    mask: torch.Tensor,
    coarse_prob: torch.Tensor | None = None,
    flow_path: str = "coarse_to_gt",
    t_min: float = 0.001,
    low_t_prob: float = 0.0,
    low_t_max: float = 0.25,
    coarse_t_max: float | None = None,
    t_train_max: float | None = None,
):
    if flow_path == "coarse_to_gt":
        if coarse_prob is None:
            raise ValueError("coarse_prob is required for flow_path=coarse_to_gt")
        return sample_flow_inputs_coarse(
            mask, coarse_prob,
            t_min=t_min, low_t_prob=low_t_prob, low_t_max=low_t_max,
            coarse_t_max=coarse_t_max, t_train_max=t_train_max,
        )
    return sample_flow_inputs_noise(
        mask, t_min=t_min, low_t_prob=low_t_prob, low_t_max=low_t_max
    )


def derive_velocity_from_x(
    x_theta: torch.Tensor,
    z_t: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    """JiT Table 1: v_theta = (x_theta - z_t) / (1 - t) for flow-consistent x-pred."""
    denom = (1.0 - t.view(-1, 1, 1, 1)).clamp(min=1e-4)
    return (x_theta - z_t) / denom


def model_forward(
    model: PixelDiT,
    x_t: torch.Tensor,
    image: torch.Tensor,
    coarse_prob: torch.Tensor,
    t: torch.Tensor,
    pred_target: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (pred_clean_state, velocity_pred).
    x-pred: network output is clean state; velocity derived for optional flow loss.
    v-pred: network output is velocity; clean state from one-step flow update.
    """
    net_out = model(x_t, image, coarse_prob, t)
    if pred_target == "x":
        pred_clean_state = net_out
        velocity_pred = derive_velocity_from_x(pred_clean_state, x_t, t)
    else:
        velocity_pred = net_out
        t_view = t.view(x_t.shape[0], 1, 1, 1)
        pred_clean_state = x_t + (1.0 - t_view) * velocity_pred
    return pred_clean_state, velocity_pred


def apply_coarse_perturbations(
    coarse_prob: torch.Tensor,
    dropout_prob: float = 0.10,
    morph_prob: float = 0.30,
) -> torch.Tensor:
    coarse = coarse_prob.clone()
    B = coarse.shape[0]
    dropped = torch.zeros(B, dtype=torch.bool, device=coarse.device)

    if dropout_prob > 0:
        dropped = torch.rand(B, device=coarse.device) < dropout_prob
        coarse[dropped] = 0.0

    if morph_prob > 0:
        jitter = (torch.rand(B, device=coarse.device) < morph_prob) & ~dropped
        for idx in jitter.nonzero(as_tuple=False).flatten().tolist():
            binary = (coarse[idx:idx + 1] >= 0.5).float()
            if torch.rand((), device=coarse.device) < 0.5:
                changed = F.max_pool2d(binary, kernel_size=3, stride=1, padding=1)
            else:
                changed = 1.0 - F.max_pool2d(1.0 - binary, kernel_size=3, stride=1, padding=1)
            coarse[idx] = changed[0]

    return coarse


@torch.no_grad()
def refine_pixel_dit(
    model: PixelDiT,
    image: torch.Tensor,
    coarse_prob: torch.Tensor,
    num_steps: int = 8,
    seed: int | None = None,
    mask_threshold: float = 0.5,
    flow_path: str = "coarse_to_gt",
    residual_scale: float | tuple[float, float, float] = 1.0,
    pred_threshold: float | None = None,
    coarse_t_max: float | None = None,
    inference_t_max: float | None = None,
    pred_target: str = "x",
    refine_mode: str = "et_only",
    et_residual_scale: float = 1.0,
    et_infer_threshold: float | None = None,
) -> torch.Tensor:
    model.eval()
    if pred_threshold is not None:
        mask_threshold = pred_threshold
    B, _, H, W = coarse_prob.shape
    device = coarse_prob.device
    et_only = refine_mode == "et_only"
    blend = et_residual_scale if et_only else residual_scale

    if flow_path == "coarse_to_gt":
        bridge = coarse_prob[:, ET_SLICE] if et_only else coarse_prob
        state = mask_to_clean_state(bridge)
    else:
        if seed is None:
            state = torch.randn(B, 3, H, W, device=device)
        else:
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)
            state = torch.randn(B, 3, H, W, device=device, generator=generator)

    t_end = resolve_inference_t_max(flow_path, coarse_t_max, inference_t_max)

    if pred_target == "x":
        if num_steps <= 1:
            t = torch.zeros(B, device=device) if flow_path == "coarse_to_gt" else torch.full((B,), t_end, device=device)
            x_theta, _ = model_forward(model, state, image, coarse_prob, t, pred_target="x")
            state = x_theta
        else:
            dt = t_end / num_steps
            for step in range(num_steps):
                t_val = min((step + 1) * dt, t_end)
                t = torch.full((B,), t_val, device=device)
                x_theta, _ = model_forward(model, state, image, coarse_prob, t, pred_target="x")
                if step == num_steps - 1:
                    state = x_theta
                else:
                    denom = max(1.0 - t_val, 1e-4)
                    state = state + dt * ((x_theta - state) / denom)
                if not torch.isfinite(state).all():
                    state = mask_to_clean_state(
                        coarse_prob[:, ET_SLICE] if et_only else coarse_prob
                    )
                    break
    else:
        dt = t_end / max(num_steps, 1)
        for step in range(num_steps):
            t = torch.full((B,), min((step + 1) * dt, t_end), device=device)
            _, velocity = model_forward(model, state, image, coarse_prob, t, pred_target="v")
            state = state + dt * velocity
            if not torch.isfinite(state).all():
                state = mask_to_clean_state(
                    coarse_prob[:, ET_SLICE] if et_only else coarse_prob
                )
                break

    et_pred_prob = clean_state_to_prob(state)
    if et_only:
        scale = float(blend) if isinstance(blend, (float, int)) else float(blend[2])
        return merge_et_refinement(
            coarse_prob, et_pred_prob, scale, mask_threshold,
            et_threshold=et_infer_threshold,
        )

    pred_prob = et_pred_prob
    if flow_path == "coarse_to_gt":
        scales = residual_scale
        if isinstance(scales, (float, int)) and scales <= 0:
            pass
        elif scales != (0.0, 0.0, 0.0):
            pred_prob = blend_residual_prob(coarse_prob, pred_prob, scales)
    return (pred_prob >= mask_threshold).float()


def average_metrics(metrics_list: list[dict]) -> dict:
    if not metrics_list:
        return {}
    keys = metrics_list[0].keys()
    return {k: sum(m[k] for m in metrics_list) / len(metrics_list) for k in keys}


def metric_delta(refined: dict, coarse: dict) -> dict:
    return {k: refined[k] - coarse[k] for k in refined.keys() if k in coarse}


def resolve_residual_scales(args) -> tuple[float, float, float]:
    scales = parse_residual_scales(args.residual_scales)
    if args.residual_scale is not None:
        s = float(args.residual_scale)
        return (s, s, s)
    return scales


def resolve_num_inference_steps(
    flow_path: str,
    pred_target: str,
    num_steps: int,
) -> int:
    """coarse_to_gt + x-pred: one-shot refine from coarse (multi-step harmed WT)."""
    if flow_path == "coarse_to_gt" and pred_target == "x" and num_steps > 1:
        return 1
    return max(1, num_steps)


def beats_coarse_baseline(
    refined: dict,
    coarse: dict,
    min_dice_gain: float = 0.0,
    max_wt_dice_drop: float = 0.015,
) -> bool:
    """ET Dice up, ET HD95 ok, WT Dice must not collapse vs coarse."""
    dice_gain = refined.get("Dice_ET", 0.0) - coarse.get("Dice_ET", 0.0)
    hd95_gain = coarse.get("HD95_ET", float("inf")) - refined.get("HD95_ET", float("inf"))
    wt_drop = coarse.get("Dice_WT", 0.0) - refined.get("Dice_WT", 0.0)
    return (
        dice_gain >= min_dice_gain
        and hd95_gain >= 0.0
        and wt_drop <= max_wt_dice_drop
    )


def checkpoint_score(refined: dict) -> float:
    """Higher is better: prioritize Dice, lightly reward lower HD95."""
    dice_et = refined.get("Dice_ET", 0.0)
    hd95_et = refined.get("HD95_ET", 100.0)
    return dice_et - 0.002 * hd95_et


def resolve_val_max_batches(val_max_batches: int) -> int | None:
    """-1 means evaluate on the full val loader (all cached val slices)."""
    return None if val_max_batches < 0 else val_max_batches


def resolve_mask_threshold(args) -> float:
    if args.pred_threshold is not None:
        return args.pred_threshold
    return args.mask_threshold


def resolve_inference_t_max(
    flow_path: str,
    coarse_t_max: float | None,
    inference_t_max: float | None = None,
) -> float:
    """Match val/test integration range to coarse_to_gt training times."""
    if flow_path != "coarse_to_gt":
        return 1.0
    if inference_t_max is not None:
        return float(inference_t_max)
    if coarse_t_max is not None:
        return float(coarse_t_max)
    return 1.0


def train_one_epoch(
    model,
    loader,
    optimizer,
    loss_fn,
    device,
    scaler,
    args,
    ema=None,
):
    model.train()
    running = {
        "loss_total": 0.0,
        "loss_flow": 0.0,
        "loss_x_mse": 0.0,
        "loss_bce": 0.0,
        "loss_dice": 0.0,
        "loss_boundary": 0.0,
        "loss_boundary_band": 0.0,
        "loss_anchor": 0.0,
        "loss_preserve": 0.0,
    }
    n = 0

    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        coarse_prob = batch["coarse_prob"].to(device, non_blocking=True)
        coarse_cond = apply_coarse_perturbations(
            coarse_prob,
            dropout_prob=args.coarse_dropout_prob,
            morph_prob=args.coarse_morph_prob,
        )
        flow_mask, flow_coarse = flow_tensors(mask, coarse_cond, args)
        coarse_t_max = args.coarse_t_max if args.flow_path == "coarse_to_gt" else None
        t_train_max = (
            args.t_train_max
            if args.flow_path == "coarse_to_gt" and args.t_train_max > 0
            else None
        )
        x_t, velocity_target, t = sample_flow_inputs(
            flow_mask,
            coarse_prob=flow_coarse,
            flow_path=args.flow_path,
            low_t_prob=args.low_t_prob,
            low_t_max=args.low_t_max,
            coarse_t_max=coarse_t_max,
            t_train_max=t_train_max,
        )
        blend = resolve_residual_blend(args)
        blend_active = (
            (isinstance(blend, (float, int)) and blend > 0)
            or blend != (0.0, 0.0, 0.0)
        )
        use_coarse_loss = (
            args.anchor_weight > 0
            or args.coarse_preserve_weight > 0
            or blend_active
        )
        loss_coarse = loss_coarse_tensor(coarse_prob, args) if use_coarse_loss else None
        loss_mask = flow_mask

        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device):
            pred_clean_state, velocity_pred = model_forward(
                model, x_t, image, coarse_cond, t, args.pred_target
            )
            loss, loss_dict = loss_fn(
                velocity_pred, velocity_target, pred_clean_state, loss_mask,
                coarse_prob=loss_coarse,
                t=t,
            )

        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            continue

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            ema.update(model)

        b = image.shape[0]
        for k in running:
            running[k] += loss_dict.get(k, 0.0) * b
        n += b

    if n == 0:
        raise RuntimeError("No training batches produced. Lower batch_size or check cache.")
    return {k: v / n for k, v in running.items()}


@torch.no_grad()
def validate(
    model,
    loader,
    device,
    num_steps: int,
    max_batches: int | None,
    seed: int = 1234,
    mask_threshold: float = 0.5,
    flow_path: str = "coarse_to_gt",
    residual_scale: float | tuple[float, float, float] = 1.0,
    pred_threshold: float | None = None,
    coarse_t_max: float | None = None,
    inference_t_max: float | None = None,
    pred_target: str = "x",
    refine_mode: str = "et_only",
    et_residual_scale: float = 1.0,
    et_infer_threshold: float | None = None,
    hard_slice_threshold: float | None = None,
):
    model.eval()
    infer_steps = resolve_num_inference_steps(flow_path, pred_target, num_steps)
    if refine_mode == "et_only" and isinstance(residual_scale, tuple):
        residual_scale = et_residual_scale
    refined_metrics = []
    coarse_metrics = []
    hard_refined = []
    hard_coarse = []

    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        image = batch["image"].to(device, non_blocking=True)
        coarse_prob = batch["coarse_prob"].to(device, non_blocking=True)
        coarse_mask = batch["coarse_mask"]
        mask = batch["mask"]
        coarse_et_dice = batch.get("coarse_et_dice")

        refined = refine_pixel_dit(
            model, image, coarse_prob,
            num_steps=infer_steps,
            seed=seed + i,
            mask_threshold=mask_threshold,
            flow_path=flow_path,
            residual_scale=residual_scale,
            pred_threshold=pred_threshold,
            coarse_t_max=coarse_t_max,
            inference_t_max=inference_t_max,
            pred_target=pred_target,
            refine_mode=refine_mode,
            et_residual_scale=et_residual_scale,
            et_infer_threshold=et_infer_threshold,
        ).cpu()

        if refined.shape != mask.shape:
            raise RuntimeError(
                f"Refined shape {tuple(refined.shape)} does not match mask {tuple(mask.shape)}"
            )
        if coarse_mask.shape != mask.shape:
            raise RuntimeError(
                f"Coarse shape {tuple(coarse_mask.shape)} does not match mask {tuple(mask.shape)}"
            )

        for b in range(refined.shape[0]):
            ref_m = compute_all_metrics(refined[b:b + 1].numpy(), mask[b:b + 1].numpy())
            co_m = compute_all_metrics(coarse_mask[b:b + 1].numpy(), mask[b:b + 1].numpy())
            refined_metrics.append(ref_m)
            coarse_metrics.append(co_m)
            is_hard = False
            if hard_slice_threshold is not None and coarse_et_dice is not None:
                cd = coarse_et_dice[b]
                if isinstance(cd, torch.Tensor):
                    cd = float(cd.item())
                is_hard = float(cd) < hard_slice_threshold
            if is_hard:
                hard_refined.append(ref_m)
                hard_coarse.append(co_m)

    out = (
        average_metrics(refined_metrics),
        average_metrics(coarse_metrics),
    )
    if hard_slice_threshold is not None:
        out = out + (
            average_metrics(hard_refined) if hard_refined else {},
            average_metrics(hard_coarse) if hard_coarse else {},
            len(hard_refined),
        )
    return out


@torch.no_grad()
def evaluate_coarse_teacher(
    loader,
    device: torch.device,
    max_batches: int | None,
) -> dict:
    """Dice/HD95 of cached coarse masks vs GT (nnU-Net teacher quality)."""
    metrics_list = []
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        coarse_mask = batch["coarse_mask"]
        mask = batch["mask"]
        metrics_list.append(
            compute_all_metrics(coarse_mask.numpy(), mask.numpy())
        )
    return average_metrics(metrics_list)


def verify_coarse_teacher(
    args,
    val_loader,
    device: torch.device,
) -> dict:
    """Ensure coarse cache matches nnunet_best.pth and meets ET Dice floor."""
    if not args.skip_coarse_verify:
        source = assert_coarse_cache_matches_ckpt(
            args.coarse_cache, args.nnunet_ckpt
        )
        ckpt_et = None
        if "val_metrics" in source:
            ckpt_et = source["val_metrics"].get("Dice_ET")
            if ckpt_et is not None:
                print(
                    f"[pixel-dit] nnU-Net ckpt recorded val Dice_ET={ckpt_et:.4f} "
                    f"(epoch {source.get('epoch', '?')})"
                )
    else:
        print("[pixel-dit] WARNING: --skip_coarse_verify set; coarse teacher unchecked.")

    max_batches = args.coarse_verify_max_batches
    if max_batches is not None and max_batches < 0:
        max_batches = None

    coarse_metrics = evaluate_coarse_teacher(val_loader, device, max_batches)
    dice_et = coarse_metrics.get("Dice_ET", 0.0)
    print(f"[pixel-dit] Cached coarse teacher on val: {metrics_summary(coarse_metrics)}")
    if not args.skip_coarse_verify and dice_et < args.min_coarse_et_dice:
        raise RuntimeError(
            f"Cached coarse ET Dice={dice_et:.4f} < required {args.min_coarse_et_dice:.4f}. "
            "Re-run precompute_coarse_masks.py --nnunet_ckpt ... --overwrite "
            "after training nnunet_best.pth."
        )
    return coarse_metrics


def apply_ckpt_training_args(args, ckpt_path: str) -> None:
    """Align architecture/mode flags with a saved checkpoint before build/load."""
    if not ckpt_path or not os.path.exists(ckpt_path):
        return
    ckpt_args = torch.load(ckpt_path, map_location="cpu").get("args", {})
    for key in (
        "refine_mode", "pred_target", "patch_size", "hidden_size", "depth", "num_heads",
        "et_residual_scale", "mri_channels", "ckpt_tag",
    ):
        if key in ckpt_args and ckpt_args[key] is not None:
            setattr(args, key, ckpt_args[key])
    if ckpt_args.get("refine_mode"):
        print(f"[pixel-dit] Checkpoint refine_mode={ckpt_args['refine_mode']}")


def build_model(args) -> PixelDiT:
    mask_ch = model_mask_channels(args)
    return PixelDiT(
        input_size=data_cfg.roi_size[0],
        patch_size=args.patch_size,
        mask_channels=mask_ch,
        coarse_channels=3,
        mri_channels=args.mri_channels,
        hidden_size=args.hidden_size,
        depth=args.depth,
        num_heads=args.num_heads,
    )


def load_pixel_checkpoint(model: PixelDiT, ckpt_path: str, device: torch.device, use_ema: bool = True):
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Pixel-DiT checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    key = "ema_state_dict" if use_ema and "ema_state_dict" in ckpt else "model_state_dict"
    ckpt_mode = ckpt.get("args", {}).get("refine_mode")
    if ckpt_mode:
        print(f"[pixel-dit] Checkpoint refine_mode={ckpt_mode}")
    model.load_state_dict(ckpt[key])
    print(f"[pixel-dit] Loaded {key} from {ckpt_path}")
    return ckpt


def resume_training_state(
    ckpt_path: str,
    model: PixelDiT,
    ema: EMA,
    optimizer: AdamW,
    device: torch.device,
):
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    if "ema_state_dict" in ckpt:
        ema.shadow.load_state_dict(ckpt["ema_state_dict"])
    if "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    start_epoch = int(ckpt.get("epoch", 0)) + 1
    print(f"[pixel-dit] Resuming from {ckpt_path} at epoch {start_epoch}")
    return start_epoch, ckpt


def save_checkpoint(path, epoch, model, ema, optimizer, val_metrics, args):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "ema_state_dict": ema.get_model().state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_metrics": val_metrics,
        "args": vars(args),
    }, path)


def main():
    args = parse_args()
    mask_threshold = resolve_mask_threshold(args)
    device = torch.device(args.device)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    cache_split = args.cache_split or f"{args.ckpt_dir}/splits.json"

    train_dl, val_dl, test_dl = get_pixel_refinement_dataloaders(
        cache_dir=args.coarse_cache,
        data_dir=args.data_dir,
        slice_dir=args.slice_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_frac=data_cfg.train_frac,
        val_frac=data_cfg.val_frac,
        seed=data_cfg.split_seed,
        cache_split=cache_split,
        et_weight=args.et_weight,
        hard_slice_power=args.hard_slice_power,
        hard_slice_min_weight=args.hard_slice_min_weight,
    )

    if args.verify_coarse_only:
        verify_coarse_teacher(args, val_dl, device)
        print("[pixel-dit] Coarse teacher verification passed.")
        return

    if args.eval_only and args.pixel_ckpt:
        apply_ckpt_training_args(args, args.pixel_ckpt)
    if args.resume_from:
        apply_ckpt_training_args(args, args.resume_from)

    model = build_model(args).to(device)
    print(
        f"Pixel-DiT parameters: {model.num_parameters:,} "
        f"(refine_mode={args.refine_mode}, mask_ch={model_mask_channels(args)})"
    )
    residual_blend = resolve_residual_blend(args)
    infer_steps = resolve_num_inference_steps(
        args.flow_path, args.pred_target, args.num_inference_steps
    )

    if not args.eval_only:
        verify_coarse_teacher(args, val_dl, device)
    elif not args.skip_coarse_verify:
        eval_loader_for_verify = val_dl if args.eval_split == "val" else test_dl
        verify_coarse_teacher(args, eval_loader_for_verify, device)

    if args.eval_only:
        ckpt = load_pixel_checkpoint(model, args.pixel_ckpt, device, use_ema=True)
        ckpt_args = ckpt.get("args", {})
        if ckpt_args.get("pred_target") and ckpt_args["pred_target"] != args.pred_target:
            print(
                f"[pixel-dit] Using pred_target={ckpt_args['pred_target']} from checkpoint "
                f"(CLI had {args.pred_target})"
            )
            args.pred_target = ckpt_args["pred_target"]
        eval_loader = val_dl if args.eval_split == "val" else test_dl
        val_out = validate(
            model, eval_loader, device,
            num_steps=infer_steps,
            max_batches=None,
            mask_threshold=mask_threshold,
            flow_path=args.flow_path,
            residual_scale=residual_blend,
            pred_threshold=args.pred_threshold,
            coarse_t_max=args.coarse_t_max,
            pred_target=args.pred_target,
            refine_mode=args.refine_mode,
            et_residual_scale=args.et_residual_scale,
            et_infer_threshold=args.et_infer_threshold,
            hard_slice_threshold=args.hard_slice_eval_threshold,
        )
        refined, coarse = val_out[0], val_out[1]
        delta = metric_delta(refined, coarse)
        print(f"Coarse  | {metrics_summary(coarse)}")
        print(f"Refined | {metrics_summary(refined)}")
        print(
            "Delta   | "
            f"Dice_ET={delta['Dice_ET']:.4f} "
            f"HD95_ET={delta['HD95_ET']:.4f} "
            f"SurfDice_ET={delta['SurfDice_ET']:.4f}"
        )
        if len(val_out) > 2 and val_out[3]:
            hard_ref, hard_co = val_out[2], val_out[3]
            n_hard = val_out[4]
            hd = metric_delta(hard_ref, hard_co)
            print(
                f"Hard slices (coarse ET Dice < {args.hard_slice_eval_threshold}, n={n_hard}) | "
                f"coarse {metrics_summary(hard_co)} | refined {metrics_summary(hard_ref)} | "
                f"ΔDice_ET={hd.get('Dice_ET', 0):+.4f}"
            )
        return

    if WANDB and not args.no_wandb:
        setup_wandb(
            project=args.wandb_project,
            run_name=f"pixel-dit-{time.strftime('%m%d-%H%M')}",
            config=vars(args),
        )

    if infer_steps != args.num_inference_steps:
        print(
            f"[pixel-dit] Using {infer_steps} inference step(s) for "
            f"{args.flow_path}+{args.pred_target} (CLI had {args.num_inference_steps})"
        )

    loss_fn = FlowMatchingSegLoss(
        flow_mse_weight=args.flow_weight,
        x_mse_weight=args.x_mse_weight,
        bce_weight=args.bce_weight,
        dice_weight=args.dice_weight,
        boundary_weight=args.boundary_weight,
        anchor_weight=args.anchor_weight,
        residual_scales=residual_blend,
        anchor_interior_weight=args.anchor_interior_weight,
        anchor_boundary_weight=args.anchor_boundary_weight,
        pred_target=args.pred_target,
        et_channel_weight=args.et_channel_weight,
        coarse_preserve_weight=args.coarse_preserve_weight,
        flow_t_max=args.flow_t_max,
        boundary_band_weight=args.boundary_band_weight,
        et_only=is_et_only(args),
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=dit_cfg.weight_decay)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    ema = EMA(model, decay=args.ema_decay)

    start_epoch = 1
    if args.resume_from:
        start_epoch, resume_ckpt = resume_training_state(
            args.resume_from, model, ema, optimizer, device
        )
        for pg in optimizer.param_groups:
            pg["lr"] = args.lr
        ckpt_pred = resume_ckpt.get("args", {}).get("pred_target")
        if ckpt_pred and ckpt_pred != args.pred_target:
            print(
                f"[pixel-dit] WARNING: checkpoint pred_target={ckpt_pred} "
                f"!= CLI --pred_target {args.pred_target}; use matching mode or fresh train."
            )
        ckpt_mode = resume_ckpt.get("args", {}).get("refine_mode")
        if ckpt_mode and ckpt_mode != args.refine_mode:
            raise RuntimeError(
                f"Checkpoint refine_mode={ckpt_mode} != CLI {args.refine_mode}. "
                "Use a matching checkpoint or fresh train."
            )
        if start_epoch > args.epochs:
            print(f"[pixel-dit] Checkpoint epoch >= target epochs ({args.epochs}); nothing to do.")
            return
        print(f"[pixel-dit] Resumed at epoch {start_epoch}, LR reset to {args.lr}")

    train_epochs = args.epochs - start_epoch + 1
    scheduler = CosineAnnealingLR(
        optimizer, T_max=max(1, train_epochs), eta_min=1e-6
    )

    best_score = float("-inf")
    best_beats_coarse = False

    print(f"\nTraining Pixel-DiT for epochs {start_epoch}-{args.epochs} on {device}")
    val_batches = resolve_val_max_batches(args.val_max_batches)
    infer_t = resolve_inference_t_max(args.flow_path, args.coarse_t_max)
    val_batches_msg = "full" if val_batches is None else str(val_batches)
    print(
        f"  nnunet_ckpt={args.nnunet_ckpt}  coarse_cache={args.coarse_cache}\n"
        f"  refine_mode={args.refine_mode}  pred_target={args.pred_target}  "
        f"flow_path={args.flow_path}  coarse_t_max={args.coarse_t_max}  "
        f"inference_t_max={infer_t}  steps={infer_steps}  "
        f"val_max_batches={val_batches_msg}\n"
        f"  residual_blend={residual_blend}  mask_threshold={mask_threshold}\n"
        f"  loss: flow={args.flow_weight} (t<={args.flow_t_max}) x_mse={args.x_mse_weight} "
        f"preserve={args.coarse_preserve_weight} dice={args.dice_weight} "
        f"bce={args.bce_weight} boundary={args.boundary_weight} "
        f"band={args.boundary_band_weight} anchor={args.anchor_weight} "
        f"et_ch_w={args.et_channel_weight}\n"
        f"  hard_slice: power={args.hard_slice_power} et_w={args.et_weight} "
        f"t_train_max={args.t_train_max} mri_ch={args.mri_channels} "
        f"ckpt_tag={args.ckpt_tag or '(legacy)'}\n"
        f"  checkpoint: ET Dice +>={args.min_refine_dice_et}, HD95 ok, "
        f"WT drop <={args.max_wt_dice_drop}"
    )
    print("-" * 60)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(
            model, train_dl, optimizer, loss_fn, device, scaler, args, ema=ema
        )
        scheduler.step()

        if epoch == 1 or epoch % 5 == 0:
            val_out = validate(
                ema.get_model(),
                val_dl,
                device,
                num_steps=infer_steps,
                max_batches=val_batches,
                mask_threshold=mask_threshold,
                flow_path=args.flow_path,
                residual_scale=residual_blend,
                pred_threshold=args.pred_threshold,
                coarse_t_max=args.coarse_t_max,
                pred_target=args.pred_target,
                refine_mode=args.refine_mode,
                et_residual_scale=args.et_residual_scale,
                et_infer_threshold=args.et_infer_threshold,
                hard_slice_threshold=args.hard_slice_eval_threshold,
            )
            refined_metrics, coarse_metrics = val_out[0], val_out[1]
            elapsed = time.time() - t0
            loss_extra = ""
            if args.pred_target == "x":
                loss_extra = f" x_mse={train_metrics.get('loss_x_mse', 0):.4f}"
            hard_msg = ""
            if len(val_out) > 2 and val_out[3]:
                hd = metric_delta(val_out[2], val_out[3])
                hard_msg = (
                    f" | hard(n={val_out[4]}) ΔDice_ET={hd.get('Dice_ET', 0):+.4f}"
                )
            delta = metric_delta(refined_metrics, coarse_metrics)
            print(
                f"Epoch {epoch:3d}/{args.epochs} | "
                f"loss={train_metrics['loss_total']:.4f} "
                f"flow={train_metrics['loss_flow']:.4f}{loss_extra} | "
                f"ET Dice {refined_metrics.get('Dice_ET', 0):.4f} "
                f"(coarse {coarse_metrics.get('Dice_ET', 0):.4f}, "
                f"Δ{delta.get('Dice_ET', 0):+.4f}) | "
                f"WT {refined_metrics.get('Dice_WT', 0):.4f}"
                f"{hard_msg} | {elapsed:.1f}s",
                flush=True,
            )

            if WANDB and not args.no_wandb:
                delta = metric_delta(refined_metrics, coarse_metrics)
                wandb.log({
                    "epoch": epoch,
                    "lr": optimizer.param_groups[0]["lr"],
                    **{f"train/{k}": v for k, v in train_metrics.items()},
                    **{f"val/{k}": v for k, v in refined_metrics.items()},
                    **{f"val_coarse/{k}": v for k, v in coarse_metrics.items()},
                    **{f"val_delta/{k}": v for k, v in delta.items()},
                })

                if epoch % 20 == 0:
                    batch = next(iter(val_dl))
                    img = batch["image"].to(device)[:4]
                    coarse = batch["coarse_prob"].to(device)[:4]
                    gt = batch["mask"][:4]
                    refined = refine_pixel_dit(
                        ema.get_model(), img, coarse,
                        num_steps=infer_steps,
                        seed=4321,
                        mask_threshold=mask_threshold,
                        flow_path=args.flow_path,
                        residual_scale=residual_blend,
                        pred_threshold=args.pred_threshold,
                        coarse_t_max=args.coarse_t_max,
                        pred_target=args.pred_target,
                        refine_mode=args.refine_mode,
                        et_residual_scale=args.et_residual_scale,
                        et_infer_threshold=args.et_infer_threshold,
                    )
                    log_seg_images(epoch, img, refined.cpu(), gt, tag="val_pixel_dit")

            score = checkpoint_score(refined_metrics)
            beats_coarse = beats_coarse_baseline(
                refined_metrics,
                coarse_metrics,
                min_dice_gain=args.min_refine_dice_et,
                max_wt_dice_drop=args.max_wt_dice_drop,
            )
            if not all(math.isfinite(v) for v in refined_metrics.values()):
                beats_coarse = False
            improved = beats_coarse and (
                score > best_score or not best_beats_coarse
            )
            if improved:
                best_score = max(best_score, score)
                best_beats_coarse = best_beats_coarse or beats_coarse
                save_checkpoint(
                    ckpt_path(args, "best"),
                    epoch, model, ema, optimizer, refined_metrics, args,
                )
                delta = metric_delta(refined_metrics, coarse_metrics)
                print(
                    f"  Saved best checkpoint "
                    f"(score={score:.4f}, ET Dice={refined_metrics.get('Dice_ET', 0):.4f}, "
                    f"ΔDice_ET={delta.get('Dice_ET', 0):+.4f}, "
                    f"ΔHD95_ET={delta.get('HD95_ET', 0):+.4f})"
                )
        else:
            loss_extra = ""
            if args.pred_target == "x":
                loss_extra = f" x_mse={train_metrics.get('loss_x_mse', 0):.4f}"
            print(
                f"Epoch {epoch:3d}/{args.epochs} | "
                f"loss={train_metrics['loss_total']:.4f} "
                f"flow={train_metrics['loss_flow']:.4f}{loss_extra}",
                flush=True,
            )

        if epoch % args.save_every == 0:
            save_checkpoint(
                ckpt_path(args, f"epoch{epoch}"),
                epoch, model, ema, optimizer, {}, args,
            )

    save_checkpoint(
        ckpt_path(args, "last"),
        args.epochs, model, ema, optimizer, {}, args,
    )
    print(
        f"\nDone. Best checkpoint score: {best_score:.4f} "
        f"(beat coarse on val: {best_beats_coarse})"
    )


if __name__ == "__main__":
    main()
