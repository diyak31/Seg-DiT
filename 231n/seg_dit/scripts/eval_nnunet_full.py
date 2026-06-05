"""
Full-val nnU-Net eval with optional TTA and ET threshold calibration.

Phase 1 of ET>0.90 stack. Saves best thresholds to et_thresholds.json.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader

from config import data_cfg
from data.dataset import SliceDataset, get_patient_splits
from utils.metrics import compute_all_metrics, metrics_summary
from utils.nnunet_infer import (
    ET_THRESHOLDS_PATH,
    load_nnunet,
    load_thresholds,
    predict_probs,
    prob_to_mask,
    save_thresholds,
)


def parse_args():
    p = argparse.ArgumentParser(description="Full-val nnU-Net eval + ET calibration")
    p.add_argument("--data_dir", type=str, default="/data")
    p.add_argument("--slice_dir", type=str, default="/checkpoints/slices")
    p.add_argument("--nnunet_ckpt", type=str, default="/checkpoints/nnunet_best.pth")
    p.add_argument("--cache_split", type=str, default="/checkpoints/splits.json")
    p.add_argument("--eval_split", type=str, default="val", choices=("val", "test"))
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers", type=int, default=data_cfg.num_workers)
    p.add_argument("--tta", action="store_true", help="4-view flip TTA")
    p.add_argument("--calibrate", action="store_true", help="Sweep ET threshold on val")
    p.add_argument("--thresholds_out", type=str, default=ET_THRESHOLDS_PATH)
    p.add_argument("--et_min", type=float, default=0.35)
    p.add_argument("--et_max", type=float, default=0.65)
    p.add_argument("--et_step", type=float, default=0.02)
    return p.parse_args()


@torch.no_grad()
def collect_probs(
    model,
    loader,
    device,
    tta: bool,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    all_probs = []
    all_masks = []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        mask = batch["mask"]
        prob = predict_probs(model, image, tta=tta).cpu()
        for b in range(prob.shape[0]):
            all_probs.append(prob[b])
            all_masks.append(mask[b])
    return all_probs, all_masks


def metrics_from_probs(
    all_probs: list[torch.Tensor],
    all_masks: list[torch.Tensor],
    thresholds: tuple[float, float, float],
) -> dict:
    metrics_list = []
    for prob, mask in zip(all_probs, all_masks):
        pred = prob_to_mask(prob.unsqueeze(0), thresholds)[0]
        metrics_list.append(compute_all_metrics(pred.numpy(), mask.numpy()))
    keys = metrics_list[0].keys()
    return {k: sum(m[k] for m in metrics_list) / len(metrics_list) for k in keys}


def calibrate_et_threshold(
    all_probs: list[torch.Tensor],
    all_masks: list[torch.Tensor],
    wt_thr: float,
    tc_thr: float,
    et_min: float,
    et_max: float,
    et_step: float,
) -> tuple[float, dict]:
    best_et = 0.5
    best_metrics = {}
    best_dice = -1.0
    et = et_min
    while et <= et_max + 1e-6:
        m = metrics_from_probs(all_probs, all_masks, (wt_thr, tc_thr, et))
        dice_et = m["Dice_ET"]
        if dice_et > best_dice:
            best_dice = dice_et
            best_et = et
            best_metrics = m
        et += et_step
    return best_et, best_metrics


def main():
    args = parse_args()
    device = torch.device(args.device)
    splits = get_patient_splits(
        args.data_dir, data_cfg.train_frac, data_cfg.val_frac, data_cfg.split_seed, args.cache_split
    )
    ds = SliceDataset(splits[args.eval_split], args.slice_dir, augment=False)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    model = load_nnunet(args.nnunet_ckpt, device)
    print(f"[nnunet-full] {args.eval_split}: {len(ds)} slices | tta={args.tta}")

    all_probs, all_masks = collect_probs(model, loader, device, tta=args.tta)

    base_thr = (0.5, 0.5, 0.5)
    base_m = metrics_from_probs(all_probs, all_masks, base_thr)
    print(f"Baseline (0.5,0.5,0.5): {metrics_summary(base_m)}")

    if args.calibrate:
        if args.eval_split != "val":
            raise ValueError("Calibrate only on val split")
        best_et, best_m = calibrate_et_threshold(
            all_probs, all_masks, 0.5, 0.5, args.et_min, args.et_max, args.et_step
        )
        thresholds = (0.5, 0.5, best_et)
        save_thresholds(thresholds, args.thresholds_out, metrics=best_m)
        print(f"Calibrated thresholds: WT=0.5 TC=0.5 ET={best_et:.3f}")
        print(f"Calibrated metrics: {metrics_summary(best_m)}")
        delta = best_m["Dice_ET"] - base_m["Dice_ET"]
        print(f"ΔDice_ET vs 0.5 threshold: {delta:+.4f}")
    else:
        thr = load_thresholds(args.thresholds_out)
        m = metrics_from_probs(all_probs, all_masks, thr)
        print(f"Loaded thresholds {thr}: {metrics_summary(m)}")
        delta = m["Dice_ET"] - base_m["Dice_ET"]
        print(f"ΔDice_ET vs 0.5 threshold: {delta:+.4f}")


if __name__ == "__main__":
    main()
