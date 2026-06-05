"""
scripts/precompute_coarse_masks.py - Cache nnU-Net coarse masks for Pixel-DiT.

Run after retraining the fixed full-resolution nnU-Net-lite. The cache stores
soft coarse probabilities for conditioning and thresholded masks for the
identity baseline.
"""

import os
import sys
import json
import argparse
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader

from config import data_cfg, nnunet_cfg
from data.dataset import SliceDataset, get_patient_splits
from models.nnunet_lite import NNUNetLite
from utils.coarse_cache import write_nnunet_source
from utils.slice_metrics import slice_et_dice


def parse_args():
    p = argparse.ArgumentParser(description="Precompute nnU-Net coarse masks")
    p.add_argument("--data_dir", type=str, default="/data")
    p.add_argument("--slice_dir", type=str, default="/checkpoints/slices")
    p.add_argument("--nnunet_ckpt", type=str, default="/checkpoints/nnunet_best.pth")
    p.add_argument("--cache_dir", type=str, default="/checkpoints/coarse_cache")
    p.add_argument("--splits", type=str, default="train,val,test")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers", type=int, default=data_cfg.num_workers)
    p.add_argument("--cache_split", type=str, default="/checkpoints/splits.json")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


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
    if result.missing_keys:
        raise RuntimeError(f"Missing nnU-Net checkpoint keys: {result.missing_keys}")
    allowed_extra = {"head_ds2.weight", "head_ds2.bias", "head_ds4.weight", "head_ds4.bias"}
    unexpected = set(result.unexpected_keys)
    if unexpected - allowed_extra:
        raise RuntimeError(f"Unexpected nnU-Net checkpoint keys: {sorted(unexpected)}")

    for p in model.parameters():
        p.requires_grad_(False)
    print(f"[nnunet] Loaded {ckpt_path}")
    return model


def assert_same_spatial(coarse_prob: torch.Tensor, image: torch.Tensor, mask: torch.Tensor) -> None:
    if image.shape[1:] != (data_cfg.n_modalities, *mask.shape[-2:]):
        raise RuntimeError(
            f"Image shape {tuple(image.shape)} is incompatible with mask {tuple(mask.shape)}"
        )
    if coarse_prob.shape != mask.shape:
        raise RuntimeError(
            f"Coarse prob shape {tuple(coarse_prob.shape)} does not match mask {tuple(mask.shape)}"
        )


@torch.no_grad()
def precompute_split(
    split_name: str,
    patient_dirs: list[str],
    nnunet: NNUNetLite,
    args,
    device: torch.device,
) -> None:
    out_dir = Path(args.cache_dir) / split_name
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = SliceDataset(patient_dirs, args.slice_dir, augment=False)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    n_saved = 0
    n_skipped = 0
    t0 = time.time()
    print(f"\n[{split_name}] {len(ds)} slices -> {out_dir}")
    metadata = {}
    metadata_path = out_dir / "metadata.json"
    if metadata_path.exists() and not args.overwrite:
        with open(metadata_path) as f:
            metadata = {record["file"]: record for record in json.load(f)}

    for batch_idx, batch in enumerate(loader):
        image = batch["image"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        patients = batch["patient"]
        slice_idxs = batch["slice_idx"].tolist()

        cache_paths = [
            out_dir / f"{patient}_s{slice_idx:03d}.pt"
            for patient, slice_idx in zip(patients, slice_idxs)
        ]
        needs_write = [args.overwrite or not path.exists() for path in cache_paths]
        if not any(needs_write):
            n_skipped += len(cache_paths)
            continue

        logits = nnunet(image)
        if isinstance(logits, list):
            logits = logits[0]
        coarse_prob = torch.sigmoid(logits)
        assert_same_spatial(coarse_prob, image, mask)
        coarse_mask = (coarse_prob >= 0.5).float()

        for i, path in enumerate(cache_paths):
            if not needs_write[i]:
                n_skipped += 1
                continue

            gt_mask = mask[i].cpu()
            et_dice = slice_et_dice(coarse_prob[i], gt_mask)
            torch.save({
                "coarse_prob": coarse_prob[i].cpu().half(),
                "coarse_mask": coarse_mask[i].cpu(),
                "gt_mask": gt_mask,
                "patient": patients[i],
                "slice_idx": int(slice_idxs[i]),
                "has_et": bool(gt_mask[2].sum().item() > 0),
                "coarse_et_dice": et_dice,
            }, path)
            metadata[path.name] = {
                "file": path.name,
                "patient": patients[i],
                "slice_idx": int(slice_idxs[i]),
                "has_et": bool(gt_mask[2].sum().item() > 0),
                "coarse_et_dice": et_dice,
            }
            n_saved += 1

        done = min((batch_idx + 1) * args.batch_size, len(ds))
        elapsed = time.time() - t0
        rate = done / max(elapsed, 1e-6)
        eta = (len(ds) - done) / rate if rate > 0 else 0.0
        print(
            f"\r  {done:5d}/{len(ds)} slices | {n_saved} saved, "
            f"{n_skipped} skipped | ETA {eta/60:.1f}m",
            end="", flush=True,
        )

    manifest = sorted(path.name for path in out_dir.glob("*.pt"))
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f)
    if len(metadata) == len(manifest):
        with open(metadata_path, "w") as f:
            json.dump([metadata[name] for name in manifest], f)
    print(f"\n  Manifest: {out_dir / 'manifest.json'} ({len(manifest)} entries)")
    if metadata_path.exists():
        print(f"  Metadata: {metadata_path} ({len(metadata)} records)")


def main():
    args = parse_args()
    device = torch.device(args.device)
    splits_to_run = [s.strip() for s in args.splits.split(",") if s.strip()]

    if not Path(args.slice_dir).exists():
        raise FileNotFoundError(f"slice_dir not found: {args.slice_dir}")

    patient_splits = get_patient_splits(
        args.data_dir,
        train_frac=data_cfg.train_frac,
        val_frac=data_cfg.val_frac,
        seed=data_cfg.split_seed,
        cache_file=args.cache_split,
    )

    nnunet = load_nnunet(args.nnunet_ckpt, device)
    write_nnunet_source(args.cache_dir, args.nnunet_ckpt)
    for split in splits_to_run:
        if split not in patient_splits:
            raise ValueError(f"Unknown split {split}. Valid splits: {sorted(patient_splits)}")
        precompute_split(split, patient_splits[split], nnunet, args, device)

    print(f"\nDone. Coarse cache at: {args.cache_dir}")


if __name__ == "__main__":
    main()
