"""
scripts/train_dit_baseline.py — Train the Standard DiT baseline.

Preferred flow (fast):
    1. Train nnU-Net-lite first
    2. Run precompute_latents.py  ← caches VAE latents to disk
    3. Run this script            ← reads cached latents, MRI encoder runs live

Fallback flow (slow, ~40% more compute):
    If --latent_cache is not set or missing, falls back to running
    nnU-Net + VAE live every batch (original behavior).

Usage (cached):
    python scripts/train_dit_baseline.py \
        --data_dir    /data/brats2021 \
        --latent_cache checkpoints/latent_cache \
        --nnunet_ckpt checkpoints/nnunet_best.pth

Usage (live fallback):
    python scripts/train_dit_baseline.py \
        --data_dir    /data/brats2021 \
        --nnunet_ckpt checkpoints/nnunet_best.pth
"""

import os
import sys
import argparse
import time
from pathlib import Path
from copy import deepcopy

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

try:
    import wandb
    WANDB = True
except ImportError:
    WANDB = False

from config import data_cfg, nnunet_cfg, dit_cfg
from data.dataset import get_dataloaders, get_cached_dataloaders
from models.nnunet_lite import NNUNetLite
from models.standard_dit import StandardDiT, MRIConditioningEncoder, StandardDiTPipeline
from losses.seg_losses import DDPMLoss
from utils.metrics import compute_all_metrics, metrics_summary
from utils.viz import setup_wandb, log_seg_images


# ─────────────────────────────────────────────────────────────
# EMA
# ─────────────────────────────────────────────────────────────

class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay  = decay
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


# ─────────────────────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train Standard DiT Baseline")
    p.add_argument("--data_dir",      type=str, default="/data")
    p.add_argument("--nnunet_ckpt",   type=str, default="checkpoints/nnunet_best.pth")
    p.add_argument("--latent_cache",  type=str, default="checkpoints/latent_cache",
                   help="Path to precomputed latent cache. If missing, falls back to live encoding.")
    p.add_argument("--cache_split",   type=str, default=None)
    p.add_argument("--epochs",        type=int, default=dit_cfg.epochs)
    p.add_argument("--batch_size",    type=int, default=dit_cfg.batch_size)
    p.add_argument("--lr",            type=float, default=dit_cfg.lr)
    p.add_argument("--ckpt_dir",      type=str, default=dit_cfg.ckpt_dir)
    p.add_argument("--wandb_project", type=str, default=dit_cfg.wandb_project)
    p.add_argument("--no_wandb",      action="store_true")
    p.add_argument("--device",        type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers",   type=int, default=data_cfg.num_workers)
    return p.parse_args()


# ─────────────────────────────────────────────────────────────
# Model loaders
# ─────────────────────────────────────────────────────────────

def load_nnunet(ckpt_path: str, device: torch.device) -> NNUNetLite:
    model = NNUNetLite(
        in_channels=data_cfg.n_modalities,
        out_channels=data_cfg.n_classes,
        features=nnunet_cfg.features,
        dropout=0.0,
        deep_supervision=False,
    ).to(device).eval()
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        print(f"[nnunet] Loaded from {ckpt_path}")
    else:
        print(f"[nnunet] WARNING: {ckpt_path} not found — using random weights")
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_vae(model_id: str, device: torch.device):
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(model_id).to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    print(f"[vae] Loaded {model_id}")
    return vae


def load_ddpm_scheduler(num_train_timesteps: int, beta_schedule: str):
    from diffusers import DDPMScheduler
    return DDPMScheduler(
        num_train_timesteps=num_train_timesteps,
        beta_schedule=beta_schedule,
    )


# ─────────────────────────────────────────────────────────────
# Training loop — CACHED version
# Keys in batch: image, gt_latent, coarse_latent, gt_mask
# VAE and nnU-Net are NOT called during training.
# ─────────────────────────────────────────────────────────────

def train_one_epoch_cached(
    dit, mri_encoder, scheduler, loss_fn, optimizer, loader, device, scaler, global_step
):
    dit.train()
    mri_encoder.train()
    running_loss = 0.0
    n = 0

    for batch in loader:
        image         = batch["image"].to(device, non_blocking=True)          # (B, 4, H, W)
        gt_latent     = batch["gt_latent"].to(device, non_blocking=True)      # (B, 4, 24, 24)
        coarse_latent = batch["coarse_latent"].to(device, non_blocking=True)  # (B, 4, 24, 24)

        B = image.shape[0]
        t = torch.randint(0, scheduler.config.num_train_timesteps, (B,), device=device)
        noise = torch.randn_like(gt_latent)
        noisy_latent = scheduler.add_noise(gt_latent, noise, t)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda"):
            # MRI encoder runs live (its weights are being trained)
            mri_latent = mri_encoder(image)                                   # (B, 4, 24, 24)
            noise_pred = dit(noisy_latent, mri_latent, coarse_latent, t)
            loss = loss_fn(noise_pred, noise)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            list(dit.parameters()) + list(mri_encoder.parameters()),
            dit_cfg.grad_clip
        )
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * B
        n += B
        global_step += 1

    return running_loss / n, global_step


# ─────────────────────────────────────────────────────────────
# Training loop — LIVE (fallback, no cache)
# ─────────────────────────────────────────────────────────────

def train_one_epoch_live(
    pipeline, nnunet, loss_fn, optimizer, loader, device, scaler, global_step
):
    pipeline.dit.train()
    pipeline.mri_encoder.train()
    running_loss = 0.0
    n = 0

    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        mask  = batch["mask"].to(device, non_blocking=True)

        with torch.no_grad():
            coarse_mask = nnunet.predict(image)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda"):
            noise_pred, noise_target = pipeline(image, coarse_mask, mask)
            loss = loss_fn(noise_pred, noise_target)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            list(pipeline.dit.parameters()) + list(pipeline.mri_encoder.parameters()),
            dit_cfg.grad_clip
        )
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * image.shape[0]
        n += image.shape[0]
        global_step += 1

    return running_loss / n, global_step


# ─────────────────────────────────────────────────────────────
# Validation — uses cached coarse_latent + gt_mask for metrics
# Runs a short DDPM chain to evaluate refined mask quality.
# ─────────────────────────────────────────────────────────────

@torch.no_grad()
def validate_cached(
    dit, mri_encoder, vae, scheduler, loader, device, max_batches=30
) -> dict:
    dit.eval()
    mri_encoder.eval()
    all_metrics = []

    for i, batch in enumerate(loader):
        if i >= max_batches:
            break

        image         = batch["image"].to(device)
        coarse_latent = batch["coarse_latent"].to(device)
        gt_mask       = batch["gt_mask"]              # (B, 3, H, W) cpu

        B = image.shape[0]
        mri_latent = mri_encoder(image)

        # Short DDPM chain from noise
        latent = torch.randn_like(coarse_latent)
        scheduler.set_timesteps(dit_cfg.num_inference_steps)
        for t in scheduler.timesteps:
            t_batch = t.expand(B).to(device)
            noise_pred = dit(latent, mri_latent, coarse_latent, t_batch)
            latent = scheduler.step(noise_pred, t, latent).prev_sample

        # Decode to pixel space
        refined = vae.decode(latent / 0.18215).sample  # (B, 3, H, W)
        refined_binary = (torch.sigmoid(refined) >= 0.5).float().cpu()

        metrics = compute_all_metrics(refined_binary.numpy(), gt_mask.numpy())
        all_metrics.append(metrics)

    keys = all_metrics[0].keys()
    return {k: sum(m[k] for m in all_metrics) / len(all_metrics) for k in keys}


@torch.no_grad()
def validate_live(pipeline, nnunet, loader, device, max_batches=30) -> dict:
    pipeline.dit.eval()
    pipeline.mri_encoder.eval()
    all_metrics = []

    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        image = batch["image"].to(device)
        mask  = batch["mask"].to(device)
        coarse = nnunet.predict(image)
        refined = pipeline.refine(image, coarse, num_steps=dit_cfg.num_inference_steps)
        metrics = compute_all_metrics(refined.cpu().numpy(), mask.cpu().numpy())
        all_metrics.append(metrics)

    keys = all_metrics[0].keys()
    return {k: sum(m[k] for m in all_metrics) / len(all_metrics) for k in keys}


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    # Decide cached vs live
    cache_exists = args.latent_cache and Path(args.latent_cache).exists()
    if cache_exists:
        print(f"[mode] CACHED — reading latents from {args.latent_cache}")
    else:
        print(f"[mode] LIVE — running nnU-Net + VAE every batch (slow)")
        if args.latent_cache:
            print(f"         (cache not found at {args.latent_cache})")
        print(f"         Tip: run scripts/precompute_latents.py first")

    if WANDB and not args.no_wandb:
        setup_wandb(
            project=args.wandb_project,
            run_name=f"standard-dit-{'cached' if cache_exists else 'live'}-{time.strftime('%m%d-%H%M')}",
            config={**vars(args), "cached": cache_exists},
        )

    # ── Data ──────────────────────────────────────────────────
    print("Loading data...")
    if cache_exists:
        train_dl, val_dl, _ = get_cached_dataloaders(
            cache_dir=args.latent_cache,
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            train_frac=data_cfg.train_frac,
            val_frac=data_cfg.val_frac,
            seed=data_cfg.split_seed,
            roi_size=data_cfg.roi_size,
            cache_split=args.cache_split or f"{args.ckpt_dir}/splits.json",
        )
    else:
        train_dl, val_dl, _ = get_dataloaders(
            data_dir=args.data_dir,
            roi_size=data_cfg.roi_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            skip_empty=data_cfg.skip_empty_slices,
            train_frac=data_cfg.train_frac,
            val_frac=data_cfg.val_frac,
            seed=data_cfg.split_seed,
            cache_split=args.cache_split or f"{args.ckpt_dir}/splits.json",
        )

    # ── Models ────────────────────────────────────────────────
    dit = StandardDiT(
        input_size=dit_cfg.input_size,
        patch_size=dit_cfg.patch_size,
        hidden_size=dit_cfg.hidden_size,
        depth=dit_cfg.depth,
        num_heads=dit_cfg.num_heads,
        mlp_ratio=dit_cfg.mlp_ratio,
    ).to(device)

    mri_encoder = MRIConditioningEncoder(
        in_channels=dit_cfg.mri_in_channels,
        out_channels=dit_cfg.latent_channels,
        scale_factor=dit_cfg.vae_scale_factor,
    ).to(device)

    noise_scheduler = load_ddpm_scheduler(dit_cfg.num_train_timesteps, dit_cfg.beta_schedule)

    print(f"DiT params:         {dit.num_parameters:,}")
    print(f"MRI encoder params: {sum(p.numel() for p in mri_encoder.parameters()):,}")

    # For live mode or val-time decoding, we need VAE + nnU-Net
    vae    = None
    nnunet = None
    pipeline = None

    if cache_exists:
        # VAE only needed for validation decoding
        vae = load_vae(dit_cfg.vae_model_id, device)
    else:
        vae    = load_vae(dit_cfg.vae_model_id, device)
        nnunet = load_nnunet(args.nnunet_ckpt, device)
        pipeline = StandardDiTPipeline(
            dit=dit, mri_encoder=mri_encoder,
            vae=vae, noise_scheduler=noise_scheduler
        )

    ema = EMA(dit, decay=dit_cfg.ema_decay)
    loss_fn = DDPMLoss()
    optimizer = AdamW(
        list(dit.parameters()) + list(mri_encoder.parameters()),
        lr=args.lr, weight_decay=dit_cfg.weight_decay,
    )
    scheduler_lr = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler()

    best_dice_et = 0.0
    global_step  = 0

    print(f"\nTraining Standard DiT ({'cached' if cache_exists else 'live'}) "
          f"for {args.epochs} epochs on {device}")
    print("─" * 60)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        if cache_exists:
            train_loss, global_step = train_one_epoch_cached(
                dit, mri_encoder, noise_scheduler, loss_fn,
                optimizer, train_dl, device, scaler, global_step
            )
        else:
            train_loss, global_step = train_one_epoch_live(
                pipeline, nnunet, loss_fn, optimizer,
                train_dl, device, scaler, global_step
            )

        ema.update(dit)
        scheduler_lr.step()

        if epoch % 5 == 0 or epoch == 1:
            if cache_exists:
                val_metrics = validate_cached(
                    dit, mri_encoder, vae, noise_scheduler, val_dl, device
                )
            else:
                val_metrics = validate_live(pipeline, nnunet, val_dl, device)

            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:3d}/{args.epochs} | "
                f"ddpm_loss={train_loss:.4f} | "
                f"{metrics_summary(val_metrics)} | "
                f"{elapsed:.1f}s"
            )

            if WANDB and not args.no_wandb:
                wandb.log({
                    "epoch": epoch,
                    "global_step": global_step,
                    "lr": optimizer.param_groups[0]["lr"],
                    "train/ddpm_loss": train_loss,
                    **{f"val/{k}": v for k, v in val_metrics.items()},
                })

                if epoch % 20 == 0:
                    batch = next(iter(val_dl))
                    img = batch["image"].to(device)[:4]
                    gt  = batch["gt_mask"][:4] if "gt_mask" in batch else batch["mask"][:4]
                    coarse_lat = batch["coarse_latent"].to(device)[:4] if cache_exists else None

                    if cache_exists:
                        mri_lat = mri_encoder(img)
                        lat = torch.randn_like(coarse_lat)
                        noise_scheduler.set_timesteps(20)
                        for ts in noise_scheduler.timesteps:
                            ts_b = ts.expand(img.shape[0]).to(device)
                            np_ = dit(lat, mri_lat, coarse_lat, ts_b)
                            lat = noise_scheduler.step(np_, ts, lat).prev_sample
                        refined = (torch.sigmoid(vae.decode(lat / 0.18215).sample) >= 0.5).float()
                    else:
                        coarse = nnunet.predict(img)
                        refined = pipeline.refine(img, coarse, num_steps=20)

                    log_seg_images(epoch, img, refined.cpu(), gt, tag="val_dit")

            dice_et = val_metrics.get("Dice_ET", 0.0)
            if dice_et > best_dice_et:
                best_dice_et = dice_et
                torch.save({
                    "epoch": epoch,
                    "dit_state_dict": dit.state_dict(),
                    "ema_state_dict": ema.get_model().state_dict(),
                    "mri_encoder_state_dict": mri_encoder.state_dict(),
                    "val_metrics": val_metrics,
                }, f"{args.ckpt_dir}/dit_baseline_best.pth")
                print(f"  ✓ Saved best checkpoint (ET Dice = {dice_et:.4f})")

        else:
            print(f"Epoch {epoch:3d}/{args.epochs} | ddpm_loss={train_loss:.4f}")

        if epoch % dit_cfg.save_every == 0:
            torch.save({
                "epoch": epoch,
                "dit_state_dict": dit.state_dict(),
                "mri_encoder_state_dict": mri_encoder.state_dict(),
            }, f"{args.ckpt_dir}/dit_baseline_epoch{epoch}.pth")

    torch.save({
        "epoch": args.epochs,
        "dit_state_dict": dit.state_dict(),
        "ema_state_dict": ema.get_model().state_dict(),
        "mri_encoder_state_dict": mri_encoder.state_dict(),
    }, f"{args.ckpt_dir}/dit_baseline_last.pth")

    print(f"\nDone. Best ET Dice: {best_dice_et:.4f}")


if __name__ == "__main__":
    main()
