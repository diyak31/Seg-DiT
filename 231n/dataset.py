"""
data/dataset.py — BraTS 2021 dataset.

Handles:
  - Patient-level train/val/test splits (no leakage)
  - Loading 4 MRI modalities + segmentation label
  - Converting label → WT/TC/ET binary channels
  - 2D axial slice extraction (skip empty slices)
  - Per-modality Z-score normalization (brain mask only)
  - Returns (image [4, H, W], mask [3, H, W]) float32 tensors

Usage:
    from data.dataset import BraTS2021Dataset, get_dataloaders
    train_dl, val_dl, test_dl = get_dataloaders(data_dir, cfg)
"""

import os
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader


# ─────────────────────────────────────────────────────────────
# Label helpers
# ─────────────────────────────────────────────────────────────

def seg_to_subregions(seg: np.ndarray) -> np.ndarray:
    """
    Convert BraTS segmentation label to 3-channel binary mask.
    BraTS label values: 0=BG, 1=NCR/NET, 2=ED, 4=ET
      WT (whole tumor)    = labels 1 + 2 + 4
      TC (tumor core)     = labels 1 + 4
      ET (enhancing tumor)= label 4
    Returns float32 array of shape (3, H, W) with values in {0, 1}.
    """
    wt = (seg > 0).astype(np.float32)
    tc = ((seg == 1) | (seg == 4)).astype(np.float32)
    et = (seg == 4).astype(np.float32)
    return np.stack([wt, tc, et], axis=0)   # (3, H, W)


def normalize_volume(vol: np.ndarray) -> np.ndarray:
    """
    Z-score normalize a 3-D MRI volume using only the brain mask
    (non-zero voxels). Clips to [-5, 5] after normalization.
    """
    mask = vol > 0
    if mask.sum() == 0:
        return vol.astype(np.float32)
    mean = vol[mask].mean()
    std  = vol[mask].std() + 1e-8
    out  = (vol - mean) / std
    out  = np.clip(out, -5.0, 5.0)
    return out.astype(np.float32)


# ─────────────────────────────────────────────────────────────
# Patient list + split
# ─────────────────────────────────────────────────────────────

def get_patient_splits(
    data_dir: str,
    train_frac: float = 0.80,
    val_frac:   float = 0.10,
    seed:       int   = 42,
    cache_file: Optional[str] = None,
) -> Dict[str, List[str]]:
    """
    Returns {"train": [...], "val": [...], "test": [...]} patient dirs.
    Splits are deterministic given seed. Optionally caches to JSON.
    """
    if cache_file and os.path.exists(cache_file):
        with open(cache_file) as f:
            return json.load(f)

    root = Path(data_dir) / "TrainingData"
    patients = sorted([
        str(p) for p in root.iterdir()
        if p.is_dir() and p.name.startswith("BraTS2021_")
    ])
    rng = random.Random(seed)
    rng.shuffle(patients)

    n = len(patients)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)
    splits = {
        "train": patients[:n_train],
        "val":   patients[n_train:n_train + n_val],
        "test":  patients[n_train + n_val:],
    }
    if cache_file:
        os.makedirs(os.path.dirname(cache_file) or ".", exist_ok=True)
        with open(cache_file, "w") as f:
            json.dump(splits, f, indent=2)
    return splits


# ─────────────────────────────────────────────────────────────
# Slice index builder
# ─────────────────────────────────────────────────────────────

def build_slice_index(
    patient_dirs: List[str],
    roi_size: Tuple[int, int] = (192, 192),
    skip_empty: bool = True,
    empty_thresh: float = 1e-4,
) -> List[Tuple[str, int]]:
    """
    Returns a flat list of (patient_dir, axial_slice_idx) tuples.
    Optionally skips slices with too little tumor content.

    This pre-computation runs once and is cheap — each seg volume
    is loaded to count foreground pixels, then discarded.
    """
    index = []
    for pdir in patient_dirs:
        pdir = Path(pdir)
        name = pdir.name
        seg_path = pdir / f"{name}_seg.nii.gz"
        seg = nib.load(str(seg_path)).get_fdata().astype(np.uint8)
        # Center-crop to roi_size in x/y
        h, w, d = seg.shape
        ch, cw = h // 2, w // 2
        rh, rw = roi_size[0] // 2, roi_size[1] // 2
        seg_crop = seg[ch-rh:ch+rh, cw-rw:cw+rw, :]   # (H, W, D)

        for s in range(d):
            sl = seg_crop[:, :, s]
            if skip_empty:
                fg = (sl > 0).sum() / sl.size
                if fg < empty_thresh:
                    continue
            index.append((str(pdir), s))
    return index


# ─────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────

class BraTS2021Dataset(Dataset):
    """
    Returns 2-D axial slices as (image, mask) float32 tensors.
      image : (4, H, W)  — T1, T1ce, T2, FLAIR, z-score normalized
      mask  : (3, H, W)  — WT, TC, ET binary channels

    Args:
        patient_dirs : list of patient directory paths
        roi_size     : (H, W) center-crop size per slice
        skip_empty   : drop slices with no tumor
        augment      : apply random horizontal/vertical flips
        slice_index  : pre-built index (if None, built on __init__)
    """

    MODALITIES = ("t1", "t1ce", "t2", "flair")

    def __init__(
        self,
        patient_dirs: List[str],
        roi_size: Tuple[int, int] = (192, 192),
        skip_empty: bool = True,
        empty_thresh: float = 1e-4,
        augment: bool = False,
        slice_index: Optional[List[Tuple[str, int]]] = None,
    ):
        self.roi_size = roi_size
        self.augment  = augment

        if slice_index is not None:
            self.index = slice_index
        else:
            print(f"Building slice index for {len(patient_dirs)} patients...")
            self.index = build_slice_index(
                patient_dirs, roi_size, skip_empty, empty_thresh
            )
        print(f"  → {len(self.index)} usable slices")

    def __len__(self) -> int:
        return len(self.index)

    def _load_patient(self, pdir: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load and normalize all 4 modalities + seg for one patient.
        Returns:
            imgs : (4, H, W, D) float32
            seg  : (H, W, D) uint8
        """
        pdir = Path(pdir)
        name = pdir.name
        imgs = []
        for mod in self.MODALITIES:
            vol = nib.load(str(pdir / f"{name}_{mod}.nii.gz")).get_fdata()
            vol = normalize_volume(vol)
            imgs.append(vol)
        imgs = np.stack(imgs, axis=0)  # (4, H, W, D)
        seg  = nib.load(str(pdir / f"{name}_seg.nii.gz")).get_fdata().astype(np.uint8)
        return imgs, seg

    def _center_crop_2d(self, arr2d: np.ndarray) -> np.ndarray:
        """Center-crop a 2-D array (or first two dims of N-D) to roi_size."""
        h, w = arr2d.shape[-2], arr2d.shape[-1]
        rh, rw = self.roi_size[0] // 2, self.roi_size[1] // 2
        ch, cw = h // 2, w // 2
        if arr2d.ndim == 2:
            return arr2d[ch-rh:ch+rh, cw-rw:cw+rw]
        return arr2d[..., ch-rh:ch+rh, cw-rw:cw+rw]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        pdir, s = self.index[idx]
        imgs, seg = self._load_patient(pdir)

        # Extract axial slice
        img_sl = imgs[:, :, :, s]     # (4, H, W)
        seg_sl = seg[:, :, s]          # (H, W)

        # Center crop
        img_sl = self._center_crop_2d(img_sl)  # (4, roi_h, roi_w)
        seg_sl = self._center_crop_2d(seg_sl)  # (roi_h, roi_w)

        # Convert seg to subregion channels
        mask = seg_to_subregions(seg_sl)       # (3, roi_h, roi_w)

        # Random augmentation (horizontal / vertical flip)
        if self.augment:
            if random.random() > 0.5:
                img_sl = img_sl[:, :, ::-1].copy()
                mask   = mask[:, :, ::-1].copy()
            if random.random() > 0.5:
                img_sl = img_sl[:, ::-1, :].copy()
                mask   = mask[:, ::-1, :].copy()

        return {
            "image":      torch.from_numpy(img_sl),   # (4, H, W) float32
            "mask":       torch.from_numpy(mask),     # (3, H, W) float32
            "patient":    Path(pdir).name,
            "slice_idx":  s,
        }


# ─────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────

def get_dataloaders(
    data_dir: str,
    roi_size: Tuple[int, int] = (192, 192),
    batch_size: int = 8,
    num_workers: int = 4,
    skip_empty: bool = True,
    train_frac: float = 0.80,
    val_frac:   float = 0.10,
    seed:       int   = 42,
    cache_split: Optional[str] = "checkpoints/splits.json",
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader, test_loader).
    Train set has augmentation; val/test do not.
    """
    splits = get_patient_splits(
        data_dir, train_frac, val_frac, seed, cache_file=cache_split
    )

    train_ds = BraTS2021Dataset(
        splits["train"], roi_size=roi_size,
        skip_empty=skip_empty, augment=True
    )
    val_ds = BraTS2021Dataset(
        splits["val"],   roi_size=roi_size,
        skip_empty=skip_empty, augment=False
    )
    test_ds = BraTS2021Dataset(
        splits["test"],  roi_size=roi_size,
        skip_empty=skip_empty, augment=False
    )

    train_dl = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_dl = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_dl = DataLoader(
        test_ds, batch_size=1, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    return train_dl, val_dl, test_dl


# ─────────────────────────────────────────────────────────────
# Cached Latent Dataset (for Standard DiT training)
# ─────────────────────────────────────────────────────────────

class CachedLatentDataset(Dataset):
    """
    Loads precomputed VAE latents from disk instead of running
    VAE + nnU-Net-lite live during DiT training.

    Each .pt file contains:
        gt_latent     : (4, 24, 24) fp16  — VAE encoding of GT mask
        coarse_latent : (4, 24, 24) fp16  — VAE encoding of coarse mask
        coarse_mask   : (3, H, W)  float32 — coarse mask in pixel space
        gt_mask       : (3, H, W)  float32 — GT mask in pixel space (for metrics)
        patient       : str
        slice_idx     : int

    The MRI image is NOT cached here because the MRI conditioning
    encoder's weights change during DiT training. The raw MRI is loaded
    from disk on-the-fly (fast, already normalized).

    Args:
        cache_dir  : path to split subfolder, e.g. /checkpoints/latent_cache/train
        raw_ds     : the underlying BraTS2021Dataset (same split, no augmentation)
                     used to fetch the MRI image for each slice
        augment    : random flips applied consistently to image + latents
    """

    def __init__(
        self,
        cache_dir: str,
        raw_ds: "BraTS2021Dataset",
        augment: bool = False,
    ):
        self.cache_dir = Path(cache_dir)
        self.augment   = augment

        # Load manifest for fast file listing
        manifest_path = self.cache_dir / "manifest.json"
        if manifest_path.exists():
            import json
            with open(manifest_path) as f:
                self.files = [self.cache_dir / name for name in json.load(f)]
        else:
            self.files = sorted(self.cache_dir.glob("*.pt"))

        if len(self.files) == 0:
            raise FileNotFoundError(
                f"No cached latents found at {cache_dir}. "
                "Run scripts/precompute_latents.py first."
            )

        # Build a lookup from (patient, slice_idx) → raw_ds index
        # so we can fetch the MRI image for each cached slice
        self._raw_lookup: dict = {}
        for i, item in enumerate(raw_ds.index):
            pdir, sidx = item
            pid = Path(pdir).name
            self._raw_lookup[(pid, sidx)] = i
        self._raw_ds = raw_ds

        print(f"CachedLatentDataset: {len(self.files)} slices from {cache_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        data = torch.load(self.files[idx], map_location="cpu")

        patient   = data["patient"]
        slice_idx = data["slice_idx"]

        # Load MRI from raw dataset (needed for MRI conditioning encoder)
        raw_idx = self._raw_lookup.get((patient, slice_idx))
        if raw_idx is not None:
            raw = self._raw_ds[raw_idx]
            image = raw["image"]                  # (4, H, W) float32
        else:
            # Fallback: return zeros (shouldn't happen if splits match)
            image = torch.zeros(4, *data["gt_mask"].shape[-2:])

        # Cast latents to float32 for training (stored as fp16 to save disk)
        gt_latent     = data["gt_latent"].float()      # (4, 24, 24)
        coarse_latent = data["coarse_latent"].float()  # (4, 24, 24)
        coarse_mask   = data["coarse_mask"]            # (3, H, W)
        gt_mask       = data["gt_mask"]               # (3, H, W)

        # Augmentation: consistent flips across image and pixel-space masks
        # (latents are small spatial tensors — flipping them consistently
        # with the image requires matching the spatial flip)
        if self.augment:
            if random.random() > 0.5:
                image         = image[:, :, ::-1].copy() if isinstance(image, np.ndarray) else image.flip(-1)
                gt_mask       = gt_mask.flip(-1)
                coarse_mask   = coarse_mask.flip(-1)
                gt_latent     = gt_latent.flip(-1)
                coarse_latent = coarse_latent.flip(-1)
            if random.random() > 0.5:
                image         = image.flip(-2)
                gt_mask       = gt_mask.flip(-2)
                coarse_mask   = coarse_mask.flip(-2)
                gt_latent     = gt_latent.flip(-2)
                coarse_latent = coarse_latent.flip(-2)

        return {
            "image":          image,           # (4, H, W)   for MRI encoder
            "gt_latent":      gt_latent,       # (4, 24, 24) training target
            "coarse_latent":  coarse_latent,   # (4, 24, 24) conditioning
            "coarse_mask":    coarse_mask,     # (3, H, W)   for viz
            "gt_mask":        gt_mask,         # (3, H, W)   for metrics
            "patient":        patient,
            "slice_idx":      slice_idx,
        }


def get_cached_dataloaders(
    cache_dir:   str,
    data_dir:    str,
    batch_size:  int = 4,
    num_workers: int = 4,
    train_frac:  float = 0.80,
    val_frac:    float = 0.10,
    seed:        int   = 42,
    roi_size:    Tuple[int, int] = (192, 192),
    cache_split: Optional[str] = "checkpoints/splits.json",
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader, test_loader) backed by cached latents.
    Falls back to raw BraTS2021Dataset if cache_dir doesn't exist.
    """
    cache_path = Path(cache_dir)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Latent cache not found at {cache_dir}. "
            "Run: python scripts/precompute_latents.py"
        )

    splits = get_patient_splits(
        data_dir, train_frac, val_frac, seed, cache_file=cache_split
    )

    def _make(split_name: str, augment: bool, bs: int) -> DataLoader:
        raw_ds = BraTS2021Dataset(
            splits[split_name], roi_size=roi_size,
            skip_empty=True, augment=False,
        )
        cached_ds = CachedLatentDataset(
            cache_dir=str(cache_path / split_name),
            raw_ds=raw_ds,
            augment=augment,
        )
        return DataLoader(
            cached_ds,
            batch_size=bs,
            shuffle=(split_name == "train"),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split_name == "train"),
        )

    train_dl = _make("train", augment=True,  bs=batch_size)
    val_dl   = _make("val",   augment=False, bs=batch_size)
    test_dl  = _make("test",  augment=False, bs=1)
    return train_dl, val_dl, test_dl
