"""Build metadata sidecars for cached Pixel-DiT coarse masks."""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch


def parse_args():
    p = argparse.ArgumentParser(description="Build coarse-cache metadata sidecars")
    p.add_argument("--cache_dir", type=str, default="/checkpoints/coarse_cache")
    p.add_argument("--splits", type=str, default="train,val,test")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def cache_files(split_dir: Path) -> list[Path]:
    manifest_path = split_dir / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path) as f:
            return [split_dir / name for name in json.load(f)]
    return sorted(split_dir.glob("*.pt"))


def read_record(fpath: Path) -> dict:
    from utils.slice_metrics import slice_et_dice

    item = torch.load(fpath, map_location="cpu")
    coarse_et_dice = item.get("coarse_et_dice")
    if coarse_et_dice is None:
        coarse_et_dice = slice_et_dice(item["coarse_prob"], item["gt_mask"])
    return {
        "file": fpath.name,
        "patient": item["patient"],
        "slice_idx": int(item["slice_idx"]),
        "has_et": bool(item["has_et"]),
        "coarse_et_dice": float(coarse_et_dice),
    }


def load_existing(metadata_path: Path) -> dict[str, dict]:
    if not metadata_path.exists():
        return {}
    try:
        with open(metadata_path) as f:
            records = json.load(f)
    except json.JSONDecodeError:
        print(f"[warn] Ignoring invalid partial metadata: {metadata_path}", flush=True)
        return {}
    return {
        record["file"]: record
        for record in records
        if isinstance(record, dict) and "file" in record
    }


def write_metadata(metadata_path: Path, records_by_file: dict[str, dict], files: list[Path]) -> None:
    ordered = [
        records_by_file[fpath.name]
        for fpath in files
        if fpath.name in records_by_file
    ]
    tmp_path = metadata_path.with_suffix(".json.tmp")
    with open(tmp_path, "w") as f:
        json.dump(ordered, f)
    tmp_path.replace(metadata_path)


def build_split(split_dir: Path, overwrite: bool = False, num_workers: int = 8) -> None:
    metadata_path = split_dir / "metadata.json"

    files = cache_files(split_dir)
    if not files:
        raise FileNotFoundError(f"No coarse-cache files found in {split_dir}")

    records_by_file = {} if overwrite else load_existing(metadata_path)
    if len(records_by_file) == len(files):
        print(f"[skip] {metadata_path} already has {len(files)} records")
        return

    missing_files = [fpath for fpath in files if fpath.name not in records_by_file]
    if records_by_file:
        print(
            f"[resume] {len(records_by_file)}/{len(files)} records already present; "
            f"{len(missing_files)} remaining",
            flush=True,
        )

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        for i, record in enumerate(executor.map(read_record, missing_files), 1):
            records_by_file[record["file"]] = record
            completed = len(records_by_file)
            if i % 1000 == 0 or i == len(missing_files):
                write_metadata(metadata_path, records_by_file, files)
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-6)
                eta = (len(missing_files) - i) / rate if rate > 0 else 0.0
                print(
                    f"  {completed:5d}/{len(files)} files | ETA {eta/60:.1f}m",
                    flush=True,
                )

    missing_after = [fpath.name for fpath in files if fpath.name not in records_by_file]
    if missing_after:
        raise RuntimeError(f"Metadata build incomplete for {split_dir}: {len(missing_after)} missing records")

    write_metadata(metadata_path, records_by_file, files)
    print(f"[done] {metadata_path} ({len(records_by_file)} records)")


def main():
    args = parse_args()
    cache_dir = Path(args.cache_dir)
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        split_dir = cache_dir / split
        print(f"\n[{split}] {split_dir}")
        build_split(split_dir, overwrite=args.overwrite, num_workers=args.num_workers)


if __name__ == "__main__":
    main()
