"""
utils/coarse_cache.py — Link coarse mask cache to nnU-Net checkpoint provenance.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch


def write_nnunet_source(cache_dir: str, nnunet_ckpt: str) -> Dict[str, Any]:
    """Record which nnU-Net checkpoint built the coarse cache."""
    ckpt_path = Path(nnunet_ckpt).resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"nnU-Net checkpoint not found: {ckpt_path}")

    stat = ckpt_path.stat()
    meta: Dict[str, Any] = {
        "nnunet_ckpt": str(ckpt_path),
        "mtime": stat.st_mtime,
        "size": stat.st_size,
    }
    ckpt = torch.load(ckpt_path, map_location="cpu")
    meta["epoch"] = int(ckpt.get("epoch", -1))
    val_metrics = ckpt.get("val_metrics")
    if isinstance(val_metrics, dict):
        meta["val_metrics"] = val_metrics

    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "nnunet_source.json"
    out_path.write_text(json.dumps(meta, indent=2))
    print(f"[coarse-cache] Wrote {out_path}")
    if "val_metrics" in meta:
        dice_et = meta["val_metrics"].get("Dice_ET")
        if dice_et is not None:
            print(f"[coarse-cache] nnU-Net ckpt val Dice_ET={dice_et:.4f}")
    return meta


def load_nnunet_source(cache_dir: str) -> Dict[str, Any]:
    path = Path(cache_dir) / "nnunet_source.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run scripts/precompute_coarse_masks.py "
            f"--overwrite after training nnunet_best.pth."
        )
    return json.loads(path.read_text())


def assert_coarse_cache_matches_ckpt(
    cache_dir: str,
    nnunet_ckpt: str,
    *,
    allow_missing_source: bool = False,
) -> Dict[str, Any]:
    """Fail fast if cache was built from a different nnU-Net file than requested."""
    try:
        recorded = load_nnunet_source(cache_dir)
    except FileNotFoundError:
        if allow_missing_source:
            return {}
        raise

    ckpt_path = Path(nnunet_ckpt).resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"nnU-Net checkpoint not found: {ckpt_path}")

    recorded_path = Path(recorded["nnunet_ckpt"]).resolve()
    if recorded_path != ckpt_path:
        raise RuntimeError(
            f"Coarse cache was built from {recorded_path}, "
            f"but training expects {ckpt_path}. "
            "Re-run precompute_coarse_masks.py --overwrite."
        )

    stat = ckpt_path.stat()
    if recorded.get("mtime") != stat.st_mtime or recorded.get("size") != stat.st_size:
        raise RuntimeError(
            f"nnunet_best.pth changed since coarse cache was built "
            f"(cache mtime={recorded.get('mtime')}, ckpt mtime={stat.st_mtime}). "
            "Re-run: precompute_coarse_masks.py --nnunet_ckpt ... --overwrite"
        )
    return recorded
