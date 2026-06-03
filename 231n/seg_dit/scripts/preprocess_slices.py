"""
scripts/preprocess_slices.py — Convert BraTS NIfTI volumes to 2D numpy slices.

Run ONCE before training. Saves each usable axial slice as a small .npz file:
  {out_dir}/{patient}/{patient}_s{slice_idx:03d}.npz
  → {"image": (4, 192, 192) float32, "mask": (3, 192, 192) float32}

This eliminates the per-slice NIfTI loading bottleneck during training.
Loading a .npz is ~100x faster than loading a full 3D NIfTI volume.

Expected runtime: ~20-30 min for all 1251 patients on A100 CPU cores.
Disk usage: ~22K slices × ~600KB each ≈ ~13GB in the checkpoint volume.

Usage:
    python scripts/preprocess_slices.py \
        --data_dir /data \
        --out_dir  /checkpoints/slices \
        --num_workers 8
"""

import os
import sys
import argparse
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import nibabel as nib

from data.dataset import get_patient_splits, normalize_volume, seg_to_subregions


ROI_SIZE    = (192, 192)
EMPTY_THRESH = 0.05
MODALITIES   = ("t1", "t1ce", "t2", "flair")


def process_patient(args):
    """Process one patient — called in a subprocess."""
    pdir, out_dir, overwrite = args
    pdir    = Path(pdir)
    name    = pdir.name
    pat_out = Path(out_dir) / name
    pat_out.mkdir(parents=True, exist_ok=True)

    # Load seg to find usable slices
    seg = nib.load(str(pdir / f"{name}_seg.nii.gz")).get_fdata().astype(np.uint8)
    h, w, d = seg.shape
    ch, cw  = h // 2, w // 2
    rh, rw  = ROI_SIZE[0] // 2, ROI_SIZE[1] // 2
    seg_crop = seg[ch-rh:ch+rh, cw-rw:cw+rw, :]

    usable = [
        s for s in range(d)
        if (seg_crop[:, :, s] > 0).sum() / seg_crop[:, :, s].size >= EMPTY_THRESH
    ]
    if not usable:
        return name, 0

    # Load all modalities once
    imgs = np.stack([
        normalize_volume(nib.load(str(pdir / f"{name}_{mod}.nii.gz")).get_fdata())
        for mod in MODALITIES
    ], axis=0)  # (4, H, W, D)

    saved = 0
    for s in usable:
        out_path = pat_out / f"{name}_s{s:03d}.npz"
        if out_path.exists() and not overwrite:
            saved += 1
            continue
        img_sl = imgs[:, ch-rh:ch+rh, cw-rw:cw+rw, s]  # (4, 192, 192)
        mask   = seg_to_subregions(seg_crop[:, :, s])    # (3, 192, 192)
        np.savez_compressed(str(out_path), image=img_sl, mask=mask)
        saved += 1

    return name, saved


def parse_args():
    p = argparse.ArgumentParser(description="Preprocess BraTS slices to .npz")
    p.add_argument("--data_dir",    type=str, default="/data")
    p.add_argument("--out_dir",     type=str, default="/checkpoints/slices")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--overwrite",   action="store_true")
    p.add_argument("--splits",      type=str, default="train,val,test")
    p.add_argument("--cache_split", type=str, default="/checkpoints/splits.json")
    return p.parse_args()


def main():
    args = parse_args()

    patient_splits = get_patient_splits(
        args.data_dir,
        cache_file=args.cache_split,
    )

    splits_to_run = [s.strip() for s in args.splits.split(",")]
    all_patients  = []
    for split in splits_to_run:
        all_patients.extend(patient_splits[split])

    print(f"Processing {len(all_patients)} patients → {args.out_dir}")
    os.makedirs(args.out_dir, exist_ok=True)

    tasks = [(p, args.out_dir, args.overwrite) for p in all_patients]

    t0           = time.time()
    total_slices = 0
    completed    = 0

    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        futures = {executor.submit(process_patient, t): t[0] for t in tasks}
        for future in as_completed(futures):
            name, n   = future.result()
            total_slices += n
            completed    += 1
            if completed % 50 == 0 or completed == len(tasks):
                elapsed = time.time() - t0
                eta     = elapsed / completed * (len(tasks) - completed)
                print(f"  {completed}/{len(tasks)} patients | "
                      f"{total_slices} slices | ETA {eta/60:.1f}m")

    print(f"\nDone in {(time.time()-t0)/60:.1f}m — "
          f"{total_slices} slices saved to {args.out_dir}")


if __name__ == "__main__":
    main()
