"""
scripts/train_nnunet.py — Train the nnU-Net-lite coarse segmenter.

Usage:
    python scripts/train_nnunet.py \
        --data_dir /data \
        --slice_dir /checkpoints/slices \
        --epochs 100 \
        --batch_size 16

Outputs:
    checkpoints/nnunet_best.pth   (best val Dice)
    checkpoints/nnunet_last.pth   (last epoch)
    checkpoints/splits.json       (patient split cache)
"""

import os
import sys
import argparse
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

try:
    import wandb
    WANDB = True
except ImportError:
    WANDB = False

from config import data_cfg, nnunet_cfg
from data.dataset import get_dataloaders
from models.nnunet_lite import NNUNetLite, deep_supervision_loss
from losses.seg_losses import CombinedSegLoss
from utils.metrics import compute_all_metrics, metrics_summary
from utils.viz import setup_wandb, log_seg_images


def assert_mask_shape(pred: torch.Tensor, target: torch.Tensor, where: str) -> None:
    if pred.shape[-2:] != target.shape[-2:]:
        raise RuntimeError(
            f"{where}: prediction spatial shape {tuple(pred.shape[-2:])} "
            f"does not match target {tuple(target.shape[-2:])}"
        )


def parse_args():
    p = argparse.ArgumentParser(description="Train nnU-Net-lite")
    p.add_argument("--data_dir",      type=str,   default="/data")
    p.add_argument("--slice_dir",     type=str,   default="/checkpoints/slices")
    p.add_argument("--epochs",        type=int,   default=nnunet_cfg.epochs)
    p.add_argument("--batch_size",    type=int,   default=nnunet_cfg.batch_size)
    p.add_argument("--lr",            type=float, default=nnunet_cfg.lr)
    p.add_argument("--ckpt_dir",      type=str,   default=nnunet_cfg.ckpt_dir)
    p.add_argument("--wandb_project", type=str,   default="seg-dit-baselines")
    p.add_argument("--no_wandb",      action="store_true")
    p.add_argument("--device",        type=str,   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers",   type=int,   default=data_cfg.num_workers)
    p.add_argument("--cache_split",   type=str,   default=None)
    return p.parse_args()


def train_one_epoch(model, loader, optimizer, loss_fn, device, epoch, scaler):
    model.train()
    running = {"loss_total": 0.0, "loss_dice_ce": 0.0, "loss_boundary": 0.0}
    n = 0

    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        mask  = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda"):
            preds = model(image)
            assert_mask_shape(preds[0] if isinstance(preds, list) else preds, mask, "train")
            total_loss, loss_dict = deep_supervision_loss(preds, mask, loss_fn)

        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        b = image.shape[0]
        for k in running:
            running[k] += loss_dict.get(k, loss_dict.get(f"scale0_{k}", 0.0)) * b
        n += b

    return {k: v / n for k, v in running.items()}


@torch.no_grad()
def validate(model, loader, device, max_batches=50):
    model.eval()
    all_metrics = []

    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        image = batch["image"].to(device, non_blocking=True)
        mask  = batch["mask"].to(device, non_blocking=True)
        pred  = model.predict(image)
        assert_mask_shape(pred, mask, "validate")
        metrics = compute_all_metrics(pred.cpu().numpy(), mask.cpu().numpy())
        all_metrics.append(metrics)

    keys = all_metrics[0].keys()
    return {k: sum(m[k] for m in all_metrics) / len(all_metrics) for k in keys}


def main():
    args   = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    if WANDB and not args.no_wandb:
        setup_wandb(
            project=args.wandb_project,
            run_name=f"nnunet-lite-{time.strftime('%m%d-%H%M')}",
            config=vars(args),
        )

    # Data
    print("Loading data...")
    train_dl, val_dl, test_dl = get_dataloaders(
        data_dir=args.data_dir,
        slice_dir=args.slice_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_frac=data_cfg.train_frac,
        val_frac=data_cfg.val_frac,
        seed=data_cfg.split_seed,
        cache_split=args.cache_split or f"{args.ckpt_dir}/splits.json",
    )

    # Model
    model = NNUNetLite(
        in_channels=data_cfg.n_modalities,
        out_channels=data_cfg.n_classes,
        features=nnunet_cfg.features,
        dropout=nnunet_cfg.dropout,
        deep_supervision=True,
    ).to(device)
    print(f"nnU-Net-lite parameters: {model.num_parameters:,}")

    # Loss
    loss_fn = CombinedSegLoss(
        dice_weight=nnunet_cfg.dice_weight,
        ce_weight=nnunet_cfg.ce_weight,
    )

    # Optimizer + scheduler
    optimizer    = AdamW(model.parameters(), lr=args.lr, weight_decay=nnunet_cfg.weight_decay)
    warmup_sched = LinearLR(optimizer, start_factor=0.1, total_iters=nnunet_cfg.warmup_epochs)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=args.epochs - nnunet_cfg.warmup_epochs, eta_min=1e-6)
    scheduler    = SequentialLR(optimizer, [warmup_sched, cosine_sched], milestones=[nnunet_cfg.warmup_epochs])
    scaler       = torch.amp.GradScaler()

    best_dice_et = 0.0

    print(f"\nTraining for {args.epochs} epochs on {device}")
    print("─" * 60)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_metrics = train_one_epoch(model, train_dl, optimizer, loss_fn, device, epoch, scaler)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            val_metrics = validate(model, val_dl, device)
            elapsed     = time.time() - t0

            print(
                f"Epoch {epoch:3d}/{args.epochs} | "
                f"loss={train_metrics['loss_total']:.4f} | "
                f"{metrics_summary(val_metrics)} | "
                f"{elapsed:.1f}s"
            )

            if WANDB and not args.no_wandb:
                wandb.log({
                    "epoch": epoch,
                    "lr": optimizer.param_groups[0]["lr"],
                    **{f"train/{k}": v for k, v in train_metrics.items()},
                    **{f"val/{k}": v for k, v in val_metrics.items()},
                })

                if epoch % 20 == 0:
                    batch = next(iter(val_dl))
                    img   = batch["image"].to(device)[:4]
                    msk   = batch["mask"].to(device)[:4]
                    pred  = model.predict(img)
                    log_seg_images(epoch, img, pred, msk, tag="val")

            dice_et = val_metrics.get("Dice_ET", 0.0)
            if dice_et > best_dice_et:
                best_dice_et = dice_et
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                }, f"{args.ckpt_dir}/nnunet_best.pth")
                print(f"  ✓ Saved best checkpoint (ET Dice = {dice_et:.4f})")

        else:
            print(f"Epoch {epoch:3d}/{args.epochs} | loss={train_metrics['loss_total']:.4f}")

        if epoch % nnunet_cfg.save_every == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
            }, f"{args.ckpt_dir}/nnunet_epoch{epoch}.pth")

    torch.save({"epoch": args.epochs, "model_state_dict": model.state_dict()},
               f"{args.ckpt_dir}/nnunet_last.pth")
    print(f"\nDone. Best ET Dice: {best_dice_et:.4f}")


if __name__ == "__main__":
    main()
