#!/usr/bin/env python3
"""Stream-extract BraTS2021_Training_Data.tar from the local challenge zip."""

import argparse
import json
import tarfile
import zipfile
from pathlib import Path


TRAINING_TAR = "BraTS2021_Training_Data.tar"


def parse_args():
    p = argparse.ArgumentParser(description="Extract BraTS2021_Training_Data.tar from a zip")
    p.add_argument("--zip_path", type=str, default="/data/BRaTS_2021_Task_1_Dataset.zip")
    p.add_argument("--parts_dir", type=str, default=None)
    p.add_argument("--dest", type=str, default="/data")
    p.add_argument("--cleanup_parts", action="store_true")
    p.add_argument("--cleanup_zip", action="store_true")
    p.add_argument("--overwrite_marker", action="store_true")
    return p.parse_args()


def safe_target(dest: Path, member_name: str) -> Path:
    target = (dest / member_name).resolve()
    if not str(target).startswith(str(dest.resolve())):
        raise RuntimeError(f"Unsafe tar path: {member_name}")
    return target


def main():
    args = parse_args()
    zip_path = Path(args.zip_path)
    dest = Path(args.dest)
    marker = dest / ".brats2021_training_data_extracted.json"
    if marker.exists() and not args.overwrite_marker:
        print(f"Extraction marker exists, skipping: {marker}", flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists() and args.parts_dir:
        parts_dir = Path(args.parts_dir)
        parts = sorted(parts_dir.glob("part_*"))
        if not parts:
            raise FileNotFoundError(f"No zip chunks found in {parts_dir}")
        print(f"Assembling {len(parts)} zip chunks into {zip_path}", flush=True)
        with zip_path.open("wb") as out:
            for i, part in enumerate(parts, start=1):
                print(f"  chunk {i}/{len(parts)}: {part.name}", flush=True)
                with part.open("rb") as src:
                    while True:
                        block = src.read(16 * 1024 * 1024)
                        if not block:
                            break
                        out.write(block)
    if not zip_path.exists():
        raise FileNotFoundError(zip_path)

    patient_count = 0
    file_count = 0
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        if TRAINING_TAR not in names:
            raise FileNotFoundError(f"{TRAINING_TAR} not found in {zip_path}")
        with zf.open(TRAINING_TAR) as tar_stream:
            with tarfile.open(fileobj=tar_stream, mode="r|") as tf:
                for member in tf:
                    safe_target(dest, member.name)
                    tf.extract(member, dest)
                    file_count += 1
                    name = Path(member.name).name
                    if member.isdir() and name.startswith("BraTS2021_"):
                        patient_count += 1
                    if file_count % 1000 == 0:
                        print(f"Extracted {file_count} tar entries; patient dirs seen={patient_count}", flush=True)

    marker.write_text(
        json.dumps(
            {
                "zip_path": str(zip_path),
                "tar_member": TRAINING_TAR,
                "tar_entries": file_count,
                "patient_dirs_seen": patient_count,
            },
            indent=2,
        )
    )
    if args.cleanup_parts and args.parts_dir:
        for part in Path(args.parts_dir).glob("part_*"):
            part.unlink()
    if args.cleanup_zip:
        zip_path.unlink()
    print(f"Extraction complete: {file_count} entries, {patient_count} patient dirs", flush=True)


if __name__ == "__main__":
    main()
