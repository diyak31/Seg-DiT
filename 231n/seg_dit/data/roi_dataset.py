"""ROI crop dataset for ET boundary refiner."""

from __future__ import annotations

import random
from pathlib import Path

# Bump when ROI crop/collate logic changes (visible in Modal logs).
ROI_DATASET_VERSION = 2

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from config import data_cfg
from data.dataset import PixelRefinementDataset, SliceDataset, get_patient_splits
from utils.nnunet_infer import et_bbox
from utils.slice_metrics import hard_slice_weight


def et_surface_band(coarse_et: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    coarse_bin = (coarse_et >= 0.5).float()
    pad = kernel_size // 2
    kernel = torch.ones(1, 1, kernel_size, kernel_size)
    eroded = F.conv2d(coarse_bin.unsqueeze(0).unsqueeze(0), kernel, padding=pad)
    eroded = (eroded == kernel_size ** 2).float().squeeze(0)
    return (coarse_bin.unsqueeze(0) - eroded).clamp(0.0, 1.0).squeeze(0)


def _pad_roi_chw(tensor: torch.Tensor, roi_size: int) -> torch.Tensor:
    """Force CHW ROI to exactly roi_size x roi_size (center-crop then zero-pad)."""
    _, h, w = tensor.shape
    if h > roi_size:
        top = (h - roi_size) // 2
        tensor = tensor[:, top:top + roi_size, :]
        h = roi_size
    if w > roi_size:
        left = (w - roi_size) // 2
        tensor = tensor[:, :, left:left + roi_size]
        w = roi_size
    pad_h = max(0, roi_size - h)
    pad_w = max(0, roi_size - w)
    if pad_h or pad_w:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h))
    if tensor.shape[-2:] != (roi_size, roi_size):
        raise RuntimeError(f"ROI shape {tuple(tensor.shape)} != ({roi_size}, {roi_size})")
    return tensor


def crop_box_from_masks(
    coarse_et: torch.Tensor,
    gt_et: torch.Tensor,
    margin: int,
    roi_size: int,
) -> tuple[int, int, int, int]:
    H, W = coarse_et.shape
    return et_bbox(coarse_et, gt_et, margin, roi_size, H, W)


class ROIETDataset(Dataset):
    """Crops ROIs around ET for U-Net refiner training."""

    def __init__(
        self,
        base_ds: PixelRefinementDataset,
        roi_size: int = 96,
        margin: int = 12,
        hard_slice_threshold: float = 0.75,
        et_only_with_tumor: bool = True,
        skip_perfect_coarse: bool = True,
        augment: bool = False,
    ):
        self.base_ds = base_ds
        self.roi_size = roi_size
        self.margin = margin
        self.hard_slice_threshold = hard_slice_threshold
        self.et_only_with_tumor = et_only_with_tumor
        self.skip_perfect_coarse = skip_perfect_coarse
        self.augment = augment

        self.indices = []
        self.weights = []
        for i in range(len(base_ds)):
            if et_only_with_tumor and not base_ds.has_et[i]:
                continue
            cd = base_ds.coarse_et_dice[i]
            if skip_perfect_coarse and cd >= 0.999:
                continue
            self.indices.append(i)
            self.weights.append(
                hard_slice_weight(cd, True, et_weight=5.0, power=2.0, min_weight=0.1)
            )

        if not self.indices:
            raise RuntimeError("ROIETDataset: no ET slices available for training")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict:
        item = self.base_ds[self.indices[idx]]
        image = item["image"]
        coarse = item["coarse_prob"]
        mask = item["mask"]

        t1ce = image[1]
        flair = image[3] if image.shape[0] > 3 else image[1]
        coarse_et = coarse[2]
        gt_et = mask[2]

        y0, x0, y1, x1 = crop_box_from_masks(coarse_et, gt_et, self.margin, self.roi_size)
        band = et_surface_band(coarse_et[y0:y1, x0:x1])

        roi_in = _pad_roi_chw(torch.stack([
            t1ce[y0:y1, x0:x1],
            flair[y0:y1, x0:x1],
            coarse_et[y0:y1, x0:x1],
            band,
        ], dim=0), self.roi_size)
        roi_gt = _pad_roi_chw(gt_et[y0:y1, x0:x1].unsqueeze(0), self.roi_size)
        roi_coarse = _pad_roi_chw(coarse_et[y0:y1, x0:x1].unsqueeze(0), self.roi_size)

        if self.augment and random.random() > 0.5:
            roi_in = roi_in.flip(-1)
            roi_gt = roi_gt.flip(-1)
            roi_coarse = roi_coarse.flip(-1)

        return {
            "roi_in": roi_in.float(),
            "roi_gt": roi_gt.float(),
            "roi_coarse": roi_coarse.float(),
            "coarse_et_dice": float(item.get("coarse_et_dice", self.base_ds.coarse_et_dice[self.indices[idx]])),
        }


def get_roi_dataloaders(
    cache_dir: str,
    data_dir: str,
    slice_dir: str,
    batch_size: int = 16,
    num_workers: int = 4,
    cache_split: str | None = "/checkpoints/splits.json",
    roi_size: int = 96,
    margin: int = 12,
    hard_slice_threshold: float = 0.75,
):
    splits = get_patient_splits(
        data_dir, data_cfg.train_frac, data_cfg.val_frac, data_cfg.split_seed, cache_file=cache_split
    )
    cache_path = Path(cache_dir)

    train_base = PixelRefinementDataset(
        str(cache_path / "train"),
        SliceDataset(splits["train"], slice_dir, augment=False),
        augment=False,
    )
    train_ds = ROIETDataset(
        train_base, roi_size=roi_size, margin=margin, skip_perfect_coarse=True, augment=True,
    )
    train_weights = [
        hard_slice_weight(
            train_base.coarse_et_dice[i], train_base.has_et[i], et_weight=5.0, power=2.0, min_weight=0.1
        )
        for i in train_ds.indices
    ]
    train_sampler = WeightedRandomSampler(train_weights, num_samples=len(train_weights), replacement=True)
    print(f"[roi-dataset] version={ROI_DATASET_VERSION} roi_size={roi_size} collate=fixed", flush=True)

    def _roi_collate(batch):
        from torch.utils.data.dataloader import default_collate
        fixed = []
        for item in batch:
            fixed.append({
                "roi_in": _pad_roi_chw(item["roi_in"], roi_size),
                "roi_gt": _pad_roi_chw(item["roi_gt"], roi_size),
                "roi_coarse": _pad_roi_chw(item["roi_coarse"], roi_size),
                "coarse_et_dice": item["coarse_et_dice"],
            })
        return default_collate(fixed)

    train_dl = DataLoader(
        train_ds, batch_size=batch_size, sampler=train_sampler, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=True,
        collate_fn=_roi_collate,
    )
    val_raw = SliceDataset(splits["val"], slice_dir, augment=False)
    val_base = PixelRefinementDataset(str(cache_path / "val"), val_raw, augment=False)
    val_ds = ROIETDataset(val_base, roi_size=roi_size, margin=margin, skip_perfect_coarse=False, augment=False)
    val_dl = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True, collate_fn=_roi_collate,
    )

    test_raw = SliceDataset(splits["test"], slice_dir, augment=False)
    test_base = PixelRefinementDataset(str(cache_path / "test"), test_raw, augment=False)
    test_ds = ROIETDataset(test_base, roi_size=roi_size, margin=margin, skip_perfect_coarse=False, augment=False)
    test_dl = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True, collate_fn=_roi_collate,
    )
    return train_dl, val_dl, test_dl
