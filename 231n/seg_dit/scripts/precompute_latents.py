"""
scripts/precompute_latents.py — Cache VAE latents and coarse masks before DiT training.

Runs ONCE after nnU-Net-lite training. For every slice in train/val/test:
  1. nnU-Net-lite (frozen) → coarse mask
  2. VAE encode: GT mask    → gt_latent    (4, 24, 24)
  3. VAE encode: coarse mask → coarse_latent (4, 24, 24)
  4. MRI conv encoder       → mri_latent   (4, 24, 24)

Saves one .pt file per slice:
  {cache_dir}/{split}/{patient}_s{slice_idx:03d}.pt
  → {"gt_latent": ..., "coarse_latent": ..., "mri_latent": ...,
     "gt_mask": ..., "patient": ..., "slice_idx": ...}

gt_mask is kept in pixel space (3, 192, 192) for metric computation at val time.

Usage:
    python scripts/precompute_latents.py \
        --data_dir   /data/brats2021 \
        --nnunet_ckpt checkpoints/nnunet_best.pth \
        --cache_dir  /checkpoints/latent_cache \
        --batch_size 16

Expected runtime on A100: ~20-30 min for all 1251 patients.
Disk usage: ~80K slices × ~2KB per file ≈ ~160 MB total (very cheap).
"""

import os
import sys
import argparse
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader

from config import data_cfg, nnunet_cfg, dit_cfg
from data.dataset import get_patient_splits, BraTS2021Dataset, build_slice_index
from models.nnunet_lite import NNUNetLite
from models.standard_dit import MRIConditioningEncoder


# ─────────────────────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Precompute VAE latents")
    p.add_argument("--data_dir",   type=str, default="/data")
    p.add_argument("--nnunet_ckpt", type=str, default="checkpoints/nnunet_best.pth")
    p.add_argument("--cache_dir",   type=str, default="checkpoints/latent_cache")
    p.add_argument("--cache_split", type=str, default="/checkpoints/splits.json")
    p.add_argument("--batch_size",  type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device",      type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--splits",      type=str, default="train,val,test",
                   help="Comma-separated splits to precompute")
    p.add_argument("--overwrite",   action="store_true",
                   help="Re-encode even if .pt file already exists")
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


def load_mri_encoder(device: torch.device) -> MRIConditioningEncoder:
    enc = MRIConditioningEncoder(
        in_channels=dit_cfg.mri_in_channels,
        out_channels=dit_cfg.latent_channels,
        scale_factor=dit_cfg.vae_scale_factor,
    ).to(device).eval()
    # MRI encoder is trained jointly with DiT; here we use it at init weights.
    # It will be trained from scratch during DiT training — we only cache its
    # output at init as a placeholder. Actually we should NOT cache mri_latent
    # since the MRI encoder's weights change during training.
    # → We only cache: gt_latent, coarse_latent (VAE, frozen), coarse_mask (pixel).
    # The MRI conditioning encoder runs live during training (it's fast, conv-only).
    return enc


def encode_mask_to_latent(
    mask: torch.Tensor,   # (B, 3, H, W) float in [0, 1]
    vae,
    vae_scale: float = 0.18215,
) -> torch.Tensor:
    """
    VAE-encode a 3-channel binary mask.
    VAE expects (B, 3, H, W) — mask channels map directly to RGB.
    Returns (B, 4, H/8, W/8) latent.
    """
    with torch.no_grad():
        latent = vae.encode(mask).latent_dist.sample()
    return latent * vae_scale


# ─────────────────────────────────────────────────────────────
# Per-split precompute
# ─────────────────────────────────────────────────────────────

def precompute_split(
    split_name:  str,
    patient_dirs: list,
    nnunet:      NNUNetLite,
    vae,
    device:      torch.device,
    cache_dir:   str,
    batch_size:  int,
    num_workers: int,
    overwrite:   bool,
):
    out_dir = Path(cache_dir) / split_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build dataset (no augmentation for caching)
    ds = BraTS2021Dataset(
        patient_dirs,
        roi_size=data_cfg.roi_size,
        skip_empty=data_cfg.skip_empty_slices,
        augment=False,
    )
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    n_total   = len(ds)
    n_cached  = 0
    n_skipped = 0
    t0 = time.time()

    print(f"\n[{split_name}] {n_total} slices → {out_dir}")

    for batch_idx, batch in enumerate(loader):
        image   = batch["image"].to(device)     # (B, 4, H, W)
        mask    = batch["mask"].to(device)       # (B, 3, H, W)
        patients   = batch["patient"]            # list of str
        slice_idxs = batch["slice_idx"].tolist() # list of int

        # Check which items in the batch are already cached
        cache_paths = [
            out_dir / f"{pat}_s{sidx:03d}.pt"
            for pat, sidx in zip(patients, slice_idxs)
        ]
        needs_encode = [
            not p.exists() or overwrite
            for p in cache_paths
        ]

        if not any(needs_encode):
            n_skipped += len(patients)
            continue

        # Only encode the ones we need (avoid wasting VAE compute)
        todo_idx = [i for i, need in enumerate(needs_encode) if need]
        todo_image = image[todo_idx]
        todo_mask  = mask[todo_idx]

        with torch.no_grad():
            # 1. nnU-Net-lite → coarse mask (binary, pixel space)
            coarse_mask = nnunet.predict(todo_image)          # (B', 3, H, W)

            # 2. VAE encode GT mask
            gt_latent     = encode_mask_to_latent(todo_mask,  vae)  # (B', 4, h, w)

            # 3. VAE encode coarse mask
            coarse_latent = encode_mask_to_latent(coarse_mask, vae) # (B', 4, h, w)

        # Save each slice individually (keyed by patient + slice)
        for local_i, global_i in enumerate(todo_idx):
            pat  = patients[global_i]
            sidx = slice_idxs[global_i]
            path = out_dir / f"{pat}_s{sidx:03d}.pt"

            torch.save({
                "gt_latent":     gt_latent[local_i].cpu().half(),     # fp16 to save disk
                "coarse_latent": coarse_latent[local_i].cpu().half(),
                "coarse_mask":   coarse_mask[local_i].cpu(),          # pixel-space, for viz
                "gt_mask":       todo_mask[local_i].cpu(),            # pixel-space, for metrics
                "patient":       pat,
                "slice_idx":     sidx,
            }, path)
            n_cached += 1

        # Progress
        done = batch_idx * batch_size + len(patients)
        elapsed = time.time() - t0
        rate = done / elapsed
        eta  = (n_total - done) / rate if rate > 0 else 0
        print(
            f"\r  {done:5d}/{n_total} slices | "
            f"{n_cached} encoded, {n_skipped} skipped | "
            f"ETA {eta/60:.1f}m",
            end="", flush=True,
        )

    elapsed = time.time() - t0
    print(f"\n  Done in {elapsed/60:.1f}m — {n_cached} new, {n_skipped} skipped")

    # Write a manifest so the dataset can list files without globbing
    manifest = sorted(str(p.name) for p in out_dir.glob("*.pt"))
    manifest_path = out_dir / "manifest.json"
    import json
    with open(manifest_path, "w") as f:
        json.dump(manifest, f)
    print(f"  Manifest: {manifest_path} ({len(manifest)} entries)")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    device = torch.device(args.device)
    splits_to_run = [s.strip() for s in args.splits.split(",")]

    print("Loading models...")
    nnunet = load_nnunet(args.nnunet_ckpt, device)
    vae    = load_vae(dit_cfg.vae_model_id, device)

    # Patient splits
    patient_splits = get_patient_splits(
        args.data_dir,
        train_frac=data_cfg.train_frac,
        val_frac=data_cfg.val_frac,
        seed=data_cfg.split_seed,
        cache_file=args.cache_split,
    )

    total_t0 = time.time()
    for split in splits_to_run:
        if split not in patient_splits:
            print(f"Unknown split: {split}, skipping")
            continue
        precompute_split(
            split_name=split,
            patient_dirs=patient_splits[split],
            nnunet=nnunet,
            vae=vae,
            device=device,
            cache_dir=args.cache_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            overwrite=args.overwrite,
        )

    total_elapsed = time.time() - total_t0
    print(f"\nAll done in {total_elapsed/60:.1f}m. Cache at: {args.cache_dir}")
    print("Next step: python scripts/train_dit_baseline.py --latent_cache checkpoints/latent_cache")


if __name__ == "__main__":
    main()
