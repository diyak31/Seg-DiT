#!/usr/bin/env python3
"""Extract BraTS2021_Training_Data.tar into patient folders for dataset.py."""

import argparse
import json
import tarfile
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Extract BraTS2021_Training_Data.tar")
    p.add_argument(
        "--tar_path",
        type=str,
        required=True,
        help="Path to BraTS2021_Training_Data.tar",
    )
    p.add_argument("--dest", type=str, default="/data")
    p.add_argument("--overwrite_marker", action="store_true")
    return p.parse_args()


def safe_target(dest: Path, member_name: str) -> Path:
    target = (dest / member_name).resolve()
    if not str(target).startswith(str(dest.resolve())):
        raise RuntimeError(f"Unsafe tar path: {member_name}")
    return target


def main():
    args = parse_args()
    tar_path = Path(args.tar_path)
    dest = Path(args.dest)
    if not tar_path.exists():
        raise FileNotFoundError(tar_path)

    marker = dest / ".brats2021_training_tar_extracted.json"
    if marker.exists() and not args.overwrite_marker:
        print(f"Extraction marker exists, skipping: {marker}", flush=True)
        return

    dest.mkdir(parents=True, exist_ok=True)
    patient_count = 0
    file_count = 0

    with tarfile.open(tar_path, mode="r") as tf:
        for member in tf:
            safe_target(dest, member.name)
            tf.extract(member, dest)
            file_count += 1
            name = Path(member.name).name
            if member.isdir() and name.startswith("BraTS2021_"):
                patient_count += 1
            if file_count % 1000 == 0:
                print(
                    f"Extracted {file_count} entries; patient dirs={patient_count}",
                    flush=True,
                )

    marker.write_text(
        json.dumps(
            {
                "tar_path": str(tar_path),
                "tar_entries": file_count,
                "patient_dirs_seen": patient_count,
            },
            indent=2,
        )
    )
    print(f"Done: {file_count} entries, {patient_count} patient dirs under {dest}", flush=True)


if __name__ == "__main__":
    main()
