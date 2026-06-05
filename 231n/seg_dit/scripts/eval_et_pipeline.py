"""
Evaluate full ET>0.90 stack: nnU-Net + TTA + calibrated thresholds + optional ROI refiner.

Reports full-val and hard-slice ET Dice.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import data_cfg, et_stack_cfg
from data.dataset import PixelRefinementDataset, SliceDataset, get_patient_splits
from data.roi_dataset import _pad_roi_chw, et_surface_band
from models.roi_et_refiner import ROIETRefiner
from utils.metrics import compute_all_metrics, metrics_summary
from utils.nnunet_infer import (
    load_nnunet,
    load_thresholds,
    predict_probs,
    prob_to_mask,
    should_refine_roi,
)
from utils.slice_metrics import slice_et_dice


def parse_args():
    p = argparse.ArgumentParser(description="Eval ET stack pipeline")
    p.add_argument("--data_dir", type=str, default="/data")
    p.add_argument("--slice_dir", type=str, default="/checkpoints/slices")
    p.add_argument("--coarse_cache", type=str, default="/checkpoints/coarse_cache")
    p.add_argument("--nnunet_ckpt", type=str, default="/checkpoints/nnunet_best.pth")
    p.add_argument("--roi_ckpt", type=str, default="/checkpoints/roi_et_best.pth")
    p.add_argument("--thresholds", type=str, default="/checkpoints/et_thresholds.json")
    p.add_argument("--cache_split", type=str, default="/checkpoints/splits.json")
    p.add_argument("--eval_split", type=str, default="val", choices=("val", "test"))
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers", type=int, default=data_cfg.num_workers)
    p.add_argument("--no_tta", action="store_true")
    p.add_argument("--no_roi", action="store_true")
    p.add_argument("--hard_slice_threshold", type=float, default=et_stack_cfg.hard_slice_threshold)
    p.add_argument("--roi_size", type=int, default=et_stack_cfg.roi_size)
    p.add_argument("--roi_margin", type=int, default=et_stack_cfg.roi_margin)
    return p.parse_args()


def load_roi(ckpt_path: str, device: torch.device) -> ROIETRefiner | None:
    if not ckpt_path or not os.path.exists(ckpt_path):
        return None
    model = ROIETRefiner().to(device).eval()
    ckpt = torch.load(ckpt_path, map_location=device)
    key = "ema_state_dict" if "ema_state_dict" in ckpt else "model_state_dict"
    model.load_state_dict(ckpt[key])
    print(f"[pipeline] Loaded ROI refiner from {ckpt_path}")
    return model


@torch.no_grad()
def refine_slice_et(
    roi_model: ROIETRefiner,
    image: torch.Tensor,
    coarse_prob: torch.Tensor,
    device: torch.device,
    roi_size: int,
    margin: int,
) -> torch.Tensor:
    """Return full (3,H,W) prob with refined ET channel."""
    out = coarse_prob.clone()
    coarse_et = coarse_prob[2]
    H, W = coarse_et.shape
    y0, x0, y1, x1 = _crop_box(coarse_et, margin, roi_size, H, W)
    ch, cw = y1 - y0, x1 - x0
    band = et_surface_band(coarse_et[y0:y1, x0:x1])
    t1ce = image[1, y0:y1, x0:x1]
    flair = image[3, y0:y1, x0:x1] if image.shape[0] > 3 else image[1, y0:y1, x0:x1]
    roi_in = _pad_roi_chw(
        torch.stack([t1ce, flair, coarse_et[y0:y1, x0:x1], band], dim=0), roi_size
    ).unsqueeze(0).to(device)
    roi_coarse = _pad_roi_chw(
        coarse_et[y0:y1, x0:x1].unsqueeze(0), roi_size
    ).unsqueeze(0).to(device)
    pred = roi_model(roi_in)
    refined = ROIETRefiner.blend_roi(roi_coarse, pred, residual_scale=1.0)[0, 0, :ch, :cw].cpu()
    out[2, y0:y1, x0:x1] = refined
    return out


def _crop_box(coarse_et: torch.Tensor, margin: int, roi_size: int, H: int, W: int):
    from utils.nnunet_infer import et_bbox
    return et_bbox(coarse_et, None, margin, roi_size, H, W)


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(args.device)
    thresholds = load_thresholds(args.thresholds)
    roi_model = None if args.no_roi else load_roi(args.roi_ckpt, device)
    nnunet = load_nnunet(args.nnunet_ckpt, device)

    splits = get_patient_splits(
        args.data_dir, data_cfg.train_frac, data_cfg.val_frac, data_cfg.split_seed, args.cache_split
    )
    raw = SliceDataset(splits[args.eval_split], args.slice_dir, augment=False)
    cache_ds = PixelRefinementDataset(
        str(Path(args.coarse_cache) / args.eval_split), raw, augment=False
    )
    loader = DataLoader(
        cache_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    use_tta = et_stack_cfg.use_tta and not args.no_tta
    print(
        f"[pipeline] split={args.eval_split} slices={len(cache_ds)} "
        f"tta={use_tta} thresholds={thresholds} roi={roi_model is not None}"
    )

    coarse_metrics, stack_metrics, hard_coarse, hard_stack = [], [], [], []
    n_refined = 0

    for batch in loader:
        image = batch["image"].to(device)
        mask = batch["mask"]
        coarse_et_dice_batch = batch.get("coarse_et_dice")

        mri4 = image[:, :4].to(device, non_blocking=True)
        prob = predict_probs(nnunet, mri4, tta=use_tta).cpu()
        for b in range(prob.shape[0]):
            gt = mask[b]
            coarse_prob = prob[b]
            coarse_m = compute_all_metrics(
                prob_to_mask(coarse_prob.unsqueeze(0), thresholds)[0].numpy(),
                gt.numpy(),
            )
            coarse_metrics.append(coarse_m)

            stack_prob = coarse_prob.clone()
            cd = None
            if coarse_et_dice_batch is not None:
                cd = float(coarse_et_dice_batch[b].item() if torch.is_tensor(coarse_et_dice_batch[b]) else coarse_et_dice_batch[b])

            if roi_model is not None and should_refine_roi(
                coarse_prob[2:3], args.hard_slice_threshold, coarse_et_dice=cd
            ):
                stack_prob = refine_slice_et(
                    roi_model, image[b].cpu(), coarse_prob, device, args.roi_size, args.roi_margin
                )
                n_refined += 1

            stack_m = compute_all_metrics(
                prob_to_mask(stack_prob.unsqueeze(0), thresholds)[0].numpy(),
                gt.numpy(),
            )
            stack_metrics.append(stack_m)

            is_hard = cd is not None and cd < args.hard_slice_threshold
            if is_hard:
                hard_coarse.append(coarse_m)
                hard_stack.append(stack_m)

    def avg(ms):
        if not ms:
            return {}
        keys = ms[0].keys()
        return {k: sum(m[k] for m in ms) / len(ms) for k in keys}

    coarse_avg = avg(coarse_metrics)
    stack_avg = avg(stack_metrics)
    delta = {k: stack_avg[k] - coarse_avg[k] for k in stack_avg}

    print(f"\nCoarse+TTA+thr | {metrics_summary(coarse_avg)}")
    print(f"Full stack     | {metrics_summary(stack_avg)}")
    print(
        f"Δ ET Dice={delta['Dice_ET']:+.4f}  Δ HD95_ET={delta['HD95_ET']:+.4f}  "
        f"Δ WT={delta['Dice_WT']:+.4f}  ROI refined slices={n_refined}/{len(coarse_metrics)}"
    )

    if hard_coarse:
        hc, hs = avg(hard_coarse), avg(hard_stack)
        hd = hs["Dice_ET"] - hc["Dice_ET"]
        print(
            f"Hard (coarse ET Dice < {args.hard_slice_threshold}, n={len(hard_coarse)}) | "
            f"coarse ET={hc['Dice_ET']:.4f} stack ET={hs['Dice_ET']:.4f} Δ={hd:+.4f}"
        )

    if stack_avg.get("Dice_ET", 0) >= 0.90:
        print("\n*** ET Dice >= 0.90 target met ***")
    else:
        gap = 0.90 - stack_avg.get("Dice_ET", 0)
        print(f"\nET Dice gap to 0.90: {gap:.4f}")


if __name__ == "__main__":
    main()
