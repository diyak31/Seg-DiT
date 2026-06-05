"""
data/dataset.py — BraTS 2021 dataset.

Two modes:
  1. SliceDataset (fast) — loads preprocessed .npz slice files from disk.
     Use after running scripts/preprocess_slices.py.
  2. BraTS2021Dataset (slow fallback) — loads from raw NIfTI volumes.

Usage:
    from data.dataset import get_dataloaders
    train_dl, val_dl, test_dl = get_dataloaders(data_dir, slice_dir)
"""

import os
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


# ─────────────────────────────────────────────────────────────
# Label helpers
# ─────────────────────────────────────────────────────────────

def seg_to_subregions(seg: np.ndarray) -> np.ndarray:
    wt = (seg > 0).astype(np.float32)
    tc = ((seg == 1) | (seg == 4)).astype(np.float32)
    et = (seg == 4).astype(np.float32)
    return np.stack([wt, tc, et], axis=0)


def normalize_volume(vol: np.ndarray) -> np.ndarray:
    mask = vol > 0
    if mask.sum() == 0:
        return vol.astype(np.float32)
    mean = vol[mask].mean()
    std  = vol[mask].std() + 1e-8
    out  = (vol - mean) / std
    return np.clip(out, -5.0, 5.0).astype(np.float32)


# ─────────────────────────────────────────────────────────────
# Patient splits
# ─────────────────────────────────────────────────────────────

def get_patient_splits(
    data_dir: str,
    train_frac: float = 0.80,
    val_frac:   float = 0.10,
    seed:       int   = 42,
    cache_file: Optional[str] = None,
) -> Dict[str, List[str]]:
    if cache_file and os.path.exists(cache_file):
        with open(cache_file) as f:
            return json.load(f)

    root = Path(data_dir)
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
# Fast slice dataset (loads preprocessed .npz files)
# ─────────────────────────────────────────────────────────────

class SliceDataset(Dataset):
    """
    Loads preprocessed 2D slices from .npz files.
    Each file contains {"image": (4,192,192), "mask": (3,192,192)}.

    ~100x faster than loading from raw NIfTI volumes.
    Requires scripts/preprocess_slices.py to have been run first.
    """

    def __init__(
        self,
        patient_dirs: List[str],
        slice_dir: str,
        augment: bool = False,
    ):
        self.slice_dir = Path(slice_dir)
        self.augment   = augment

        # Find all .npz files for these patients
        self.files = []
        for pdir in patient_dirs:
            name = Path(pdir).name
            pat_slice_dir = self.slice_dir / name
            if pat_slice_dir.exists():
                self.files.extend(sorted(pat_slice_dir.glob("*.npz")))

        print(f"SliceDataset: {len(self.files)} slices from {slice_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        path = self.files[idx]
        data = np.load(str(path))
        image = data["image"].astype(np.float32)  # (4, 192, 192)
        mask  = data["mask"].astype(np.float32)   # (3, 192, 192)

        if self.augment:
            if random.random() > 0.5:
                image = image[:, :, ::-1].copy()
                mask  = mask[:, :, ::-1].copy()
            if random.random() > 0.5:
                image = image[:, ::-1, :].copy()
                mask  = mask[:, ::-1, :].copy()

        name = path.parent.name
        sidx = int(path.stem.split("_s")[-1])

        return {
            "image":     torch.from_numpy(image),
            "mask":      torch.from_numpy(mask),
            "patient":   name,
            "slice_idx": sidx,
        }


# ─────────────────────────────────────────────────────────────
# Slow fallback dataset (loads from raw NIfTI — avoid if possible)
# ─────────────────────────────────────────────────────────────

def build_slice_index(
    patient_dirs: List[str],
    roi_size: Tuple[int, int] = (192, 192),
    skip_empty: bool = True,
    empty_thresh: float = 0.05,
) -> List[Tuple[str, int]]:
    index = []
    for pdir in patient_dirs:
        pdir = Path(pdir)
        name = pdir.name
        seg = nib.load(str(pdir / f"{name}_seg.nii.gz")).get_fdata().astype(np.uint8)
        h, w, d = seg.shape
        ch, cw = h // 2, w // 2
        rh, rw = roi_size[0] // 2, roi_size[1] // 2
        seg_crop = seg[ch-rh:ch+rh, cw-rw:cw+rw, :]
        for s in range(d):
            sl = seg_crop[:, :, s]
            if skip_empty and (sl > 0).sum() / sl.size < empty_thresh:
                continue
            index.append((str(pdir), s))
    return index


class BraTS2021Dataset(Dataset):
    """Slow fallback: loads from raw NIfTI volumes."""

    MODALITIES = ("t1", "t1ce", "t2", "flair")

    def __init__(
        self,
        patient_dirs: List[str],
        roi_size: Tuple[int, int] = (192, 192),
        skip_empty: bool = True,
        empty_thresh: float = 0.05,
        augment: bool = False,
        slice_index: Optional[List[Tuple[str, int]]] = None,
    ):
        self.roi_size = roi_size
        self.augment  = augment
        if slice_index is not None:
            self.index = slice_index
        else:
            print(f"Building slice index for {len(patient_dirs)} patients...")
            self.index = build_slice_index(patient_dirs, roi_size, skip_empty, empty_thresh)
        print(f"  → {len(self.index)} usable slices")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        pdir, s = self.index[idx]
        pdir = Path(pdir)
        name = pdir.name

        imgs = []
        for mod in self.MODALITIES:
            vol = nib.load(str(pdir / f"{name}_{mod}.nii.gz")).get_fdata()
            imgs.append(normalize_volume(vol))
        imgs = np.stack(imgs, axis=0)
        seg  = nib.load(str(pdir / f"{name}_seg.nii.gz")).get_fdata().astype(np.uint8)

        h, w = imgs.shape[1], imgs.shape[2]
        ch, cw = h // 2, w // 2
        rh, rw = self.roi_size[0] // 2, self.roi_size[1] // 2

        img_sl = imgs[:, ch-rh:ch+rh, cw-rw:cw+rw, s]
        seg_sl = seg[ch-rh:ch+rh, cw-rw:cw+rw, s]
        mask   = seg_to_subregions(seg_sl)

        if self.augment:
            if random.random() > 0.5:
                img_sl = img_sl[:, :, ::-1].copy()
                mask   = mask[:, :, ::-1].copy()
            if random.random() > 0.5:
                img_sl = img_sl[:, ::-1, :].copy()
                mask   = mask[:, ::-1, :].copy()

        return {
            "image":     torch.from_numpy(img_sl.astype(np.float32)),
            "mask":      torch.from_numpy(mask),
            "patient":   name,
            "slice_idx": s,
        }


# ─────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────

def get_dataloaders(
    data_dir: str,
    slice_dir: Optional[str] = None,
    roi_size: Tuple[int, int] = (192, 192),
    batch_size: int = 8,
    num_workers: int = 4,
    train_frac: float = 0.80,
    val_frac:   float = 0.10,
    seed:       int   = 42,
    cache_split: Optional[str] = "/checkpoints/splits.json",
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader, test_loader).
    Uses SliceDataset if slice_dir exists, else falls back to BraTS2021Dataset.
    """
    splits = get_patient_splits(
        data_dir, train_frac, val_frac, seed, cache_file=cache_split
    )

    use_slices = slice_dir and Path(slice_dir).exists()

    if use_slices:
        print(f"[dataset] Using preprocessed slices from {slice_dir}")
        train_ds = SliceDataset(splits["train"], slice_dir, augment=True)
        val_ds   = SliceDataset(splits["val"],   slice_dir, augment=False)
        test_ds  = SliceDataset(splits["test"],  slice_dir, augment=False)
    else:
        print(f"[dataset] WARNING: slice_dir not found, falling back to NIfTI loading (slow)")
        train_ds = BraTS2021Dataset(splits["train"], roi_size=roi_size, augment=True)
        val_ds   = BraTS2021Dataset(splits["val"],   roi_size=roi_size, augment=False)
        test_ds  = BraTS2021Dataset(splits["test"],  roi_size=roi_size, augment=False)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=True, drop_last=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True)
    test_dl  = DataLoader(test_ds,  batch_size=1, shuffle=False,
                          num_workers=num_workers, pin_memory=True)
    return train_dl, val_dl, test_dl


# ─────────────────────────────────────────────────────────────
# Cached Latent Dataset (for Standard DiT training)
# ─────────────────────────────────────────────────────────────

class CachedLatentDataset(Dataset):
    """Loads precomputed VAE latents + serves raw MRI from SliceDataset."""

    def __init__(self, cache_dir: str, raw_ds: SliceDataset, augment: bool = False):
        self.cache_dir = Path(cache_dir)
        self.augment   = augment

        manifest_path = self.cache_dir / "manifest.json"
        if manifest_path.exists():
            with open(manifest_path) as f:
                self.files = [self.cache_dir / n for n in json.load(f)]
        else:
            self.files = sorted(self.cache_dir.glob("*.pt"))

        if not self.files:
            raise FileNotFoundError(
                f"No cached latents at {cache_dir}. Run precompute_latents.py first."
            )

        # Build lookup (patient, slice_idx) → raw_ds index
        self._raw_lookup: dict = {}
        for i, fpath in enumerate(raw_ds.files):
            name = fpath.parent.name
            sidx = int(fpath.stem.split("_s")[-1])
            self._raw_lookup[(name, sidx)] = i
        self._raw_ds = raw_ds

        print(f"CachedLatentDataset: {len(self.files)} slices from {cache_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data      = torch.load(self.files[idx], map_location="cpu")
        patient   = data["patient"]
        slice_idx = data["slice_idx"]

        raw_idx = self._raw_lookup.get((patient, slice_idx))
        image   = self._raw_ds[raw_idx]["image"] if raw_idx is not None \
                  else torch.zeros(4, 192, 192)

        gt_latent     = data["gt_latent"].float()
        coarse_latent = data["coarse_latent"].float()
        coarse_mask   = data["coarse_mask"]
        gt_mask       = data["gt_mask"]

        if self.augment:
            if random.random() > 0.5:
                image = image.flip(-1); gt_mask = gt_mask.flip(-1)
                coarse_mask = coarse_mask.flip(-1)
                gt_latent = gt_latent.flip(-1); coarse_latent = coarse_latent.flip(-1)
            if random.random() > 0.5:
                image = image.flip(-2); gt_mask = gt_mask.flip(-2)
                coarse_mask = coarse_mask.flip(-2)
                gt_latent = gt_latent.flip(-2); coarse_latent = coarse_latent.flip(-2)

        return {
            "image": image, "gt_latent": gt_latent,
            "coarse_latent": coarse_latent, "coarse_mask": coarse_mask,
            "gt_mask": gt_mask, "patient": patient, "slice_idx": slice_idx,
        }


def get_cached_dataloaders(
    cache_dir: str, data_dir: str, slice_dir: str,
    batch_size: int = 4, num_workers: int = 4,
    train_frac: float = 0.80, val_frac: float = 0.10, seed: int = 42,
    cache_split: Optional[str] = "/checkpoints/splits.json",
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    splits = get_patient_splits(data_dir, train_frac, val_frac, seed, cache_file=cache_split)
    cache_path = Path(cache_dir)

    def _make(split_name, augment, bs):
        raw_ds = SliceDataset(splits[split_name], slice_dir, augment=False)
        ds = CachedLatentDataset(str(cache_path / split_name), raw_ds, augment=augment)
        return DataLoader(ds, batch_size=bs, shuffle=(split_name == "train"),
                          num_workers=num_workers, pin_memory=True,
                          drop_last=(split_name == "train"))

    return _make("train", True, batch_size), _make("val", False, batch_size), _make("test", False, 1)


# ─────────────────────────────────────────────────────────────
# Pixel-DiT refinement dataset
# ─────────────────────────────────────────────────────────────

class PixelRefinementDataset(Dataset):
    """
    Loads precomputed nnU-Net coarse masks and raw preprocessed slices.

    Each cache item contains coarse_prob, coarse_mask, gt_mask, patient,
    slice_idx, and has_et. The MRI image is loaded from SliceDataset so the
    cache stays small and aligned with the same patient split.
    """

    def __init__(self, cache_dir: str, raw_ds: SliceDataset, augment: bool = False):
        self.cache_dir = Path(cache_dir)
        self.augment = augment

        manifest_path = self.cache_dir / "manifest.json"
        if manifest_path.exists():
            with open(manifest_path) as f:
                self.files = [self.cache_dir / n for n in json.load(f)]
        else:
            self.files = sorted(self.cache_dir.glob("*.pt"))

        if not self.files:
            raise FileNotFoundError(
                f"No coarse-mask cache files at {cache_dir}. "
                "Run scripts/precompute_coarse_masks.py first."
            )

        self._raw_lookup = {}
        for i, fpath in enumerate(raw_ds.files):
            name = fpath.parent.name
            sidx = int(fpath.stem.split("_s")[-1])
            self._raw_lookup[(name, sidx)] = i
        self._raw_ds = raw_ds

        metadata = {}
        metadata_path = self.cache_dir / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path) as f:
                records = json.load(f)
            metadata = {record["file"]: record for record in records}

        self.has_et = []
        self.coarse_et_dice = []
        for fpath in self.files:
            record = metadata.get(fpath.name)
            if record is not None:
                self.has_et.append(bool(record["has_et"]))
                self.coarse_et_dice.append(float(record.get("coarse_et_dice", 1.0)))
            else:
                item = torch.load(fpath, map_location="cpu")
                self.has_et.append(bool(item["has_et"]))
                if "coarse_et_dice" in item:
                    self.coarse_et_dice.append(float(item["coarse_et_dice"]))
                else:
                    from utils.slice_metrics import slice_et_dice
                    self.coarse_et_dice.append(
                        slice_et_dice(item["coarse_prob"], item["gt_mask"])
                    )

        print(f"PixelRefinementDataset: {len(self.files)} slices from {cache_dir}")

    def __len__(self):
        return len(self.files)

    @staticmethod
    def _check_shape(name: str, tensor: torch.Tensor, expected: tuple[int, ...]) -> None:
        if tuple(tensor.shape) != expected:
            raise RuntimeError(f"{name} shape {tuple(tensor.shape)} != expected {expected}")

    def _neighbor_t1ce(self, patient: str, slice_idx: int, delta: int) -> torch.Tensor | None:
        raw_idx = self._raw_lookup.get((patient, slice_idx + delta))
        if raw_idx is None:
            return None
        return self._raw_ds[raw_idx]["image"][1].float()

    def __getitem__(self, idx):
        data = torch.load(self.files[idx], map_location="cpu")
        patient = data["patient"]
        slice_idx = int(data["slice_idx"])

        raw_idx = self._raw_lookup.get((patient, slice_idx))
        if raw_idx is None:
            raise KeyError(
                f"Coarse cache item {(patient, slice_idx)} has no matching slice in raw dataset"
            )

        raw = self._raw_ds[raw_idx]
        image = raw["image"].float()
        H, W = image.shape[-2:]
        t1ce_prev = self._neighbor_t1ce(patient, slice_idx, -1)
        t1ce_next = self._neighbor_t1ce(patient, slice_idx, 1)
        if t1ce_prev is None:
            t1ce_prev = torch.zeros(H, W)
        if t1ce_next is None:
            t1ce_next = torch.zeros(H, W)
        image = torch.cat([image, t1ce_prev.unsqueeze(0), t1ce_next.unsqueeze(0)], dim=0)
        mask = data["gt_mask"].float()
        coarse_prob = data["coarse_prob"].float()
        coarse_mask = data["coarse_mask"].float()

        self._check_shape("image", image, (6, *mask.shape[-2:]))
        self._check_shape("gt_mask", mask, (3, *image.shape[-2:]))
        self._check_shape("coarse_prob", coarse_prob, tuple(mask.shape))
        self._check_shape("coarse_mask", coarse_mask, tuple(mask.shape))

        if self.augment:
            if random.random() > 0.5:
                image = image.flip(-1)
                mask = mask.flip(-1)
                coarse_prob = coarse_prob.flip(-1)
                coarse_mask = coarse_mask.flip(-1)
            if random.random() > 0.5:
                image = image.flip(-2)
                mask = mask.flip(-2)
                coarse_prob = coarse_prob.flip(-2)
                coarse_mask = coarse_mask.flip(-2)

        return {
            "image": image,
            "coarse_prob": coarse_prob,
            "coarse_mask": coarse_mask,
            "mask": mask,
            "patient": patient,
            "slice_idx": slice_idx,
            "has_et": bool(data["has_et"]),
            "coarse_et_dice": float(
                data.get("coarse_et_dice", self.coarse_et_dice[idx])
            ),
        }


def get_pixel_refinement_dataloaders(
    cache_dir: str,
    data_dir: str,
    slice_dir: str,
    batch_size: int = 4,
    num_workers: int = 4,
    train_frac: float = 0.80,
    val_frac: float = 0.10,
    seed: int = 42,
    cache_split: Optional[str] = "/checkpoints/splits.json",
    et_weight: float = 3.0,
    hard_slice_power: float = 2.0,
    hard_slice_min_weight: float = 0.05,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    splits = get_patient_splits(data_dir, train_frac, val_frac, seed, cache_file=cache_split)
    cache_path = Path(cache_dir)

    def _make(split_name, augment, bs):
        raw_ds = SliceDataset(splits[split_name], slice_dir, augment=False)
        ds = PixelRefinementDataset(str(cache_path / split_name), raw_ds, augment=augment)
        if split_name == "train":
            from utils.slice_metrics import hard_slice_weight
            weights = [
                hard_slice_weight(
                    cd, has_et,
                    et_weight=et_weight,
                    power=hard_slice_power,
                    min_weight=hard_slice_min_weight,
                )
                for cd, has_et in zip(ds.coarse_et_dice, ds.has_et)
            ]
            sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
            return DataLoader(
                ds, batch_size=bs, sampler=sampler, shuffle=False,
                num_workers=num_workers, pin_memory=True, drop_last=True
            )
        return DataLoader(
            ds, batch_size=bs, shuffle=False,
            num_workers=num_workers, pin_memory=True
        )

    return _make("train", True, batch_size), _make("val", False, batch_size), _make("test", False, 1)
