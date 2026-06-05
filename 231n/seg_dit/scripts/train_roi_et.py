"""
Train gated ROI ET U-Net refiner (Phase 2).

Checkpoints: roi_et_best.pth, roi_et_last.pth
"""

import argparse
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from config import data_cfg, et_stack_cfg
from data.roi_dataset import get_roi_dataloaders
from models.roi_et_refiner import ROIETRefiner
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Train ROI ET refiner")
    p.add_argument("--coarse_cache", type=str, default="/checkpoints/coarse_cache")
    p.add_argument("--data_dir", type=str, default="/data")
    p.add_argument("--slice_dir", type=str, default="/checkpoints/slices")
    p.add_argument("--ckpt_dir", type=str, default="/checkpoints")
    p.add_argument("--cache_split", type=str, default="/checkpoints/splits.json")
    p.add_argument("--epochs", type=int, default=et_stack_cfg.roi_epochs)
    p.add_argument("--batch_size", type=int, default=et_stack_cfg.roi_batch_size)
    p.add_argument("--lr", type=float, default=et_stack_cfg.roi_lr)
    p.add_argument("--roi_size", type=int, default=et_stack_cfg.roi_size)
    p.add_argument("--margin", type=int, default=et_stack_cfg.roi_margin)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers", type=int, default=data_cfg.num_workers)
    p.add_argument("--resume_from", type=str, default=None)
    return p.parse_args()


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


def roi_loss(pred: torch.Tensor, target: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy(pred, target)
    inter = (pred * target).sum(dim=(1, 2, 3))
    denom = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice_soft = 1.0 - ((2 * inter + 1e-5) / (denom + 1e-5)).mean()
    preserve = F.l1_loss(pred, coarse)
    return bce + dice_soft + 0.25 * preserve


@torch.no_grad()
def validate(model, loader, device) -> float:
    model.eval()
    dices = []
    for batch in loader:
        roi_in = batch["roi_in"].to(device)
        roi_gt = batch["roi_gt"].to(device)
        roi_coarse = batch["roi_coarse"].to(device)
        pred = model(roi_in)
        blended = ROIETRefiner.blend_roi(roi_coarse, pred, residual_scale=1.0)
        for b in range(blended.shape[0]):
            dices.append(
                float(compute_roi_dice(blended[b, 0].cpu().numpy(), roi_gt[b, 0].cpu().numpy()))
            )
    return sum(dices) / max(len(dices), 1)


def compute_roi_dice(pred, target) -> float:
    pred = (pred >= 0.5).astype(float)
    target = (target >= 0.5).astype(float)
    inter = (pred * target).sum()
    denom = pred.sum() + target.sum()
    if denom == 0:
        return 1.0
    return float(2 * inter / (denom + 1e-6))


def main():
    args = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    train_dl, val_dl, _ = get_roi_dataloaders(
        cache_dir=args.coarse_cache,
        data_dir=args.data_dir,
        slice_dir=args.slice_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        cache_split=args.cache_split,
        roi_size=args.roi_size,
        margin=args.margin,
    )

    model = ROIETRefiner().to(device)
    from data.roi_dataset import ROI_DATASET_VERSION
    print(f"ROI ET refiner parameters: {model.num_parameters:,}")
    print(f"[train_roi_et] roi_dataset_version={ROI_DATASET_VERSION}", flush=True)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    ema = EMA(model)
    start_epoch = 1
    best_dice = 0.0

    if args.resume_from and os.path.exists(args.resume_from):
        ckpt = torch.load(args.resume_from, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        ema.shadow.load_state_dict(ckpt.get("ema_state_dict", ckpt["model_state_dict"]))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_dice = float(ckpt.get("best_dice", 0.0))
        print(f"Resumed from {args.resume_from} epoch {start_epoch}")

    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - start_epoch + 1), eta_min=1e-6)

    print(f"Training ROI ET for epochs {start_epoch}-{args.epochs}")
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running = 0.0
        n = 0
        t0 = time.time()
        for batch in train_dl:
            roi_in = batch["roi_in"].to(device)
            roi_gt = batch["roi_gt"].to(device)
            roi_coarse = batch["roi_coarse"].to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = model(roi_in)
            loss = roi_loss(pred, roi_gt, roi_coarse)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update(model)

            running += loss.item() * roi_in.shape[0]
            n += roi_in.shape[0]

        scheduler.step()
        val_dice = validate(ema.shadow, val_dl, device)
        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:3d}/{args.epochs} | loss={running / max(n, 1):.4f} | "
            f"val ROI Dice={val_dice:.4f} | {elapsed:.1f}s",
            flush=True,
        )

        ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.shadow.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_roi_dice": val_dice,
            "args": vars(args),
        }
        torch.save(ckpt, f"{args.ckpt_dir}/roi_et_last.pth")
        if val_dice >= best_dice:
            best_dice = val_dice
            ckpt["best_dice"] = best_dice
            torch.save(ckpt, f"{args.ckpt_dir}/roi_et_best.pth")
            print(f"  Saved roi_et_best.pth (ROI Dice={best_dice:.4f})")

    print(f"Done. Best ROI val Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
