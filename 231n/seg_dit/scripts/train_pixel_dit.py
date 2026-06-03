"""
scripts/train_pixel_dit.py - Train/evaluate the Pixel-DiT MVP.

Pixel-DiT refines WT/TC/ET masks directly in 2D pixel space using flow
matching, conditioned on MRI slices and cached nnU-Net coarse probabilities.
"""

import os
import sys
import argparse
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

from config import data_cfg, dit_cfg
from data.dataset import get_pixel_refinement_dataloaders
from losses.seg_losses import FlowMatchingSegLoss
from models.pixel_dit import PixelDiT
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
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers", type=int, default=data_cfg.num_workers)
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="seg-dit-pixel")
    p.add_argument("--cache_split", type=str, default=None)

    p.add_argument("--flow_weight", type=float, default=1.0)
    p.add_argument("--bce_weight", type=float, default=0.25)
    p.add_argument("--dice_weight", type=float, default=0.25)
    p.add_argument("--boundary_weight", type=float, default=0.10)

    p.add_argument("--patch_size", type=int, default=4)
    p.add_argument("--hidden_size", type=int, default=256)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--num_heads", type=int, default=8)

    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--num_inference_steps", type=int, default=20)
    p.add_argument("--pred_threshold", type=float, default=0.0)
    p.add_argument("--low_t_prob", type=float, default=0.0)
    p.add_argument("--low_t_max", type=float, default=0.25)
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--val_max_batches", type=int, default=30)
    p.add_argument("--et_weight", type=float, default=3.0)
    p.add_argument("--coarse_dropout_prob", type=float, default=0.10)
    p.add_argument("--coarse_morph_prob", type=float, default=0.30)

    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--pixel_ckpt", type=str, default=None)
    p.add_argument("--eval_split", type=str, default="val", choices=("val", "test"))
    return p.parse_args()


def autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda")
    return nullcontext()


def mask_to_clean_state(mask: torch.Tensor) -> torch.Tensor:
    return 2.0 * (2.0 * mask.float() - 1.0)


def sample_flow_inputs(
    mask: torch.Tensor,
    t_min: float = 0.001,
    low_t_prob: float = 0.0,
    low_t_max: float = 0.25,
):
    clean_state = mask_to_clean_state(mask)
    noise = torch.randn_like(clean_state)
    B = mask.shape[0]
    if low_t_prob > 0:
        if not 0.0 <= low_t_prob <= 1.0:
            raise ValueError(f"low_t_prob must be in [0, 1], got {low_t_prob}")
        if not t_min < low_t_max < 1.0:
            raise ValueError(f"low_t_max must be in ({t_min}, 1), got {low_t_max}")
        low_t = torch.rand(B, device=mask.device) * (low_t_max - t_min) + t_min
        high_t = torch.rand(B, device=mask.device) * (1.0 - low_t_max) + low_t_max
        t = torch.where(torch.rand(B, device=mask.device) < low_t_prob, low_t, high_t)
    else:
        t = torch.rand(B, device=mask.device) * (1.0 - t_min) + t_min
    t_view = t.view(B, 1, 1, 1)
    x_t = (1.0 - t_view) * noise + t_view * clean_state
    velocity_target = clean_state - noise
    return x_t, velocity_target, t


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
    num_steps: int = 20,
    seed: int | None = None,
    pred_threshold: float = 0.0,
) -> torch.Tensor:
    model.eval()
    B, _, H, W = coarse_prob.shape
    device = coarse_prob.device
    if seed is None:
        state = torch.randn(B, 3, H, W, device=device)
    else:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        state = torch.randn(B, 3, H, W, device=device, generator=generator)

    dt = 1.0 / num_steps
    for step in range(num_steps):
        t = torch.full((B,), step * dt, device=device)
        velocity = model(state, image, coarse_prob, t)
        state = state + dt * velocity

    return (state > pred_threshold).float()


def average_metrics(metrics_list: list[dict]) -> dict:
    if not metrics_list:
        return {}
    keys = metrics_list[0].keys()
    return {k: sum(m[k] for m in metrics_list) / len(metrics_list) for k in keys}


def metric_delta(refined: dict, coarse: dict) -> dict:
    return {k: refined[k] - coarse[k] for k in refined.keys() if k in coarse}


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
        "loss_bce": 0.0,
        "loss_dice": 0.0,
        "loss_boundary": 0.0,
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
        x_t, velocity_target, t = sample_flow_inputs(
            mask,
            low_t_prob=args.low_t_prob,
            low_t_max=args.low_t_max,
        )
        t_view = t.view(mask.shape[0], 1, 1, 1)

        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device):
            velocity_pred = model(x_t, image, coarse_cond, t)
            pred_clean_state = x_t + (1.0 - t_view) * velocity_pred
            loss, loss_dict = loss_fn(
                velocity_pred, velocity_target, pred_clean_state, mask
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            ema.update(model)

        b = image.shape[0]
        for k in running:
            running[k] += loss_dict[k] * b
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
    pred_threshold: float = 0.0,
):
    model.eval()
    refined_metrics = []
    coarse_metrics = []

    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        image = batch["image"].to(device, non_blocking=True)
        coarse_prob = batch["coarse_prob"].to(device, non_blocking=True)
        coarse_mask = batch["coarse_mask"]
        mask = batch["mask"]

        refined = refine_pixel_dit(
            model, image, coarse_prob,
            num_steps=num_steps,
            seed=seed + i,
            pred_threshold=pred_threshold,
        ).cpu()

        if refined.shape != mask.shape:
            raise RuntimeError(
                f"Refined shape {tuple(refined.shape)} does not match mask {tuple(mask.shape)}"
            )
        if coarse_mask.shape != mask.shape:
            raise RuntimeError(
                f"Coarse shape {tuple(coarse_mask.shape)} does not match mask {tuple(mask.shape)}"
            )

        refined_metrics.append(compute_all_metrics(refined.numpy(), mask.numpy()))
        coarse_metrics.append(compute_all_metrics(coarse_mask.numpy(), mask.numpy()))

    return average_metrics(refined_metrics), average_metrics(coarse_metrics)


def build_model(args) -> PixelDiT:
    return PixelDiT(
        input_size=data_cfg.roi_size[0],
        patch_size=args.patch_size,
        hidden_size=args.hidden_size,
        depth=args.depth,
        num_heads=args.num_heads,
    )


def load_pixel_checkpoint(model: PixelDiT, ckpt_path: str, device: torch.device, use_ema: bool = True):
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Pixel-DiT checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    key = "ema_state_dict" if use_ema and "ema_state_dict" in ckpt else "model_state_dict"
    model.load_state_dict(ckpt[key])
    print(f"[pixel-dit] Loaded {key} from {ckpt_path}")
    return ckpt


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
    )

    model = build_model(args).to(device)
    print(f"Pixel-DiT parameters: {model.num_parameters:,}")

    if args.eval_only:
        load_pixel_checkpoint(model, args.pixel_ckpt, device, use_ema=True)
        eval_loader = val_dl if args.eval_split == "val" else test_dl
        refined, coarse = validate(
            model, eval_loader, device,
            num_steps=args.num_inference_steps,
            max_batches=None,
            pred_threshold=args.pred_threshold,
        )
        delta = metric_delta(refined, coarse)
        print(f"Coarse  | {metrics_summary(coarse)}")
        print(f"Refined | {metrics_summary(refined)}")
        print(
            "Delta   | "
            f"Dice_ET={delta['Dice_ET']:.4f} "
            f"HD95_ET={delta['HD95_ET']:.4f} "
            f"SurfDice_ET={delta['SurfDice_ET']:.4f}"
        )
        return

    if WANDB and not args.no_wandb:
        setup_wandb(
            project=args.wandb_project,
            run_name=f"pixel-dit-{time.strftime('%m%d-%H%M')}",
            config=vars(args),
        )

    loss_fn = FlowMatchingSegLoss(
        flow_mse_weight=args.flow_weight,
        bce_weight=args.bce_weight,
        dice_weight=args.dice_weight,
        boundary_weight=args.boundary_weight,
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=dit_cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    ema = EMA(model, decay=args.ema_decay)

    best_hd95_et = float("inf")
    best_dice_et = 0.0

    print(f"\nTraining Pixel-DiT for {args.epochs} epochs on {device}")
    print("-" * 60)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(
            model, train_dl, optimizer, loss_fn, device, scaler, args, ema=ema
        )
        scheduler.step()

        if epoch == 1 or epoch % 5 == 0:
            refined_metrics, coarse_metrics = validate(
                ema.get_model(),
                val_dl,
                device,
                num_steps=args.num_inference_steps,
                max_batches=args.val_max_batches,
                pred_threshold=args.pred_threshold,
            )
            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:3d}/{args.epochs} | "
                f"loss={train_metrics['loss_total']:.4f} "
                f"flow={train_metrics['loss_flow']:.4f} | "
                f"refined {metrics_summary(refined_metrics)} | "
                f"coarse {metrics_summary(coarse_metrics)} | "
                f"{elapsed:.1f}s"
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
                        num_steps=args.num_inference_steps,
                        seed=4321,
                        pred_threshold=args.pred_threshold,
                    )
                    log_seg_images(epoch, img, refined.cpu(), gt, tag="val_pixel_dit")

            hd95_et = refined_metrics.get("HD95_ET", float("inf"))
            dice_et = refined_metrics.get("Dice_ET", 0.0)
            improved = (
                hd95_et < best_hd95_et
                or (hd95_et == best_hd95_et and dice_et > best_dice_et)
            )
            if improved:
                best_hd95_et = hd95_et
                best_dice_et = dice_et
                save_checkpoint(
                    f"{args.ckpt_dir}/pixel_dit_best.pth",
                    epoch, model, ema, optimizer, refined_metrics, args,
                )
                print(f"  Saved best checkpoint (ET HD95={hd95_et:.2f}, ET Dice={dice_et:.4f})")
        else:
            print(
                f"Epoch {epoch:3d}/{args.epochs} | "
                f"loss={train_metrics['loss_total']:.4f} "
                f"flow={train_metrics['loss_flow']:.4f}"
            )

        if epoch % args.save_every == 0:
            save_checkpoint(
                f"{args.ckpt_dir}/pixel_dit_epoch{epoch}.pth",
                epoch, model, ema, optimizer, {}, args,
            )

    save_checkpoint(
        f"{args.ckpt_dir}/pixel_dit_last.pth",
        args.epochs, model, ema, optimizer, {}, args,
    )
    print(f"\nDone. Best ET HD95: {best_hd95_et:.2f}, best ET Dice tie-break: {best_dice_et:.4f}")


if __name__ == "__main__":
    main()
