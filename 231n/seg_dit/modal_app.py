"""
modal_app.py — Run baseline training on Modal A100.

Usage:
    modal volume put -f brats2021 part_000 /brats_zip_parts/part_000
    modal run modal_app.py --task extract_zip_parts
    modal run modal_app.py --task preprocess
    modal run modal_app.py --task nnunet
    modal run modal_app.py --task pixel_all

Setup:
    modal token new
    modal volume create brats2021                 # local BraTS zip/chunks uploaded here
    modal volume create seg-dit-checkpoints
"""

import modal

# Bundle the local seg_dit code into the image
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.3.1", "torchvision==0.18.1",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "nibabel",
        "diffusers>=0.27.0",
        "transformers>=4.40.0",
        "accelerate",
        "wandb",
        "scipy",
        "scikit-image",
        "einops",
        "timm",
        "huggingface_hub",
    )
    .add_local_dir(".", remote_path="/root/seg_dit")  # copies your local code into container
)

app = modal.App("seg-dit-baselines", image=image)

data_vol = modal.Volume.from_name("brats2021",           create_if_missing=True)
ckpt_vol = modal.Volume.from_name("seg-dit-checkpoints", create_if_missing=True)

GPU = "A100-40GB"
VOLS  = {"/data": data_vol, "/checkpoints": ckpt_vol}
SLICE_DIR = "/checkpoints/slices"


# ─────────────────────────────────────────────────────────────

@app.function(cpu=4, memory=16_000, timeout=1_800)
def unit_tests():
    """Run local smoke tests inside the Modal image without requiring data volumes."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "-m", "unittest", "test_pixel_dit_mvp.py",
    ], check=True, cwd="/root/seg_dit")
    return "Modal unit tests complete"


@app.function(cpu=8, memory=24_000, timeout=14_400, volumes=VOLS)
def extract_brats_zip(zip_path: str = "/data/BRaTS_2021_Task_1_Dataset.zip"):
    """Extract uploaded BRaTS 2021 Task 1 zip into /data."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "scripts/extract_brats_zip.py",
        "--zip_path", zip_path,
        "--dest", "/data",
    ], check=True, cwd="/root/seg_dit")
    data_vol.commit()
    return "Uploaded BraTS zip extraction complete"


@app.function(cpu=8, memory=24_000, timeout=14_400, volumes=VOLS)
def extract_brats_zip_parts(parts_dir: str = "/data/brats_zip_parts"):
    """Assemble uploaded zip chunks, extract BraTS2021_Training_Data, then clean up."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "scripts/extract_brats_zip.py",
        "--zip_path", "/data/BRaTS_2021_Task_1_Dataset.zip",
        "--parts_dir", parts_dir,
        "--dest", "/data",
        "--cleanup_parts",
        "--cleanup_zip",
    ], check=True, cwd="/root/seg_dit")
    data_vol.commit()
    return "Uploaded BraTS zip chunks extracted complete"


@app.function(cpu=4, memory=8_000, timeout=1_800, volumes=VOLS)
def inspect_data():
    """Report visible BraTS patient counts in /data."""
    import json
    from pathlib import Path

    def valid_patient(path: Path) -> bool:
        return (
            path.is_dir()
            and path.name.startswith("BraTS2021_")
            and all((path / f"{path.name}_{m}.nii.gz").exists() for m in ("t1", "t1ce", "t2", "flair"))
            and (path / f"{path.name}_seg.nii.gz").exists()
        )

    roots = [
        Path("/data"),
        Path("/data/BraTS2021_Training_Data"),
    ]
    counts = {}
    for root in roots:
        if root.exists():
            counts[str(root)] = sum(1 for p in root.rglob("BraTS2021_*") if valid_patient(p))
    markers = sorted(str(p) for p in Path("/data").glob(".*brats*"))
    return json.dumps({"patient_counts": counts, "markers": markers}, indent=2)


@app.function(cpu=4, memory=8_000, timeout=1_800, volumes=VOLS)
def inspect_state():
    """Report data/checkpoint artifacts before launching expensive jobs."""
    import json
    import random
    from pathlib import Path

    def valid_patient(path: Path) -> bool:
        return (
            path.is_dir()
            and path.name.startswith("BraTS2021_")
            and all((path / f"{path.name}_{m}.nii.gz").exists() for m in ("t1", "t1ce", "t2", "flair"))
            and (path / f"{path.name}_seg.nii.gz").exists()
        )

    def count_patients(root: Path) -> int:
        return sum(1 for p in root.rglob("BraTS2021_*") if valid_patient(p)) if root.exists() else 0

    def direct_patient_count(root: Path) -> int:
        return sum(1 for p in root.iterdir() if valid_patient(p)) if root.exists() else 0

    def slice_dir_summary(path: Path):
        if not path.exists():
            return {"exists": False}
        return {
            "exists": True,
            "patient_dirs": len([p for p in path.iterdir() if p.is_dir()]),
            "npz_files": sum(1 for _ in path.rglob("*.npz")),
        }

    def split_summary(path: Path):
        if not path.exists():
            return {"exists": False}
        try:
            splits = json.loads(path.read_text())
        except Exception as exc:
            return {"exists": True, "error": str(exc)}
        return {"exists": True, **{k: len(v) for k, v in splits.items()}}

    def candidate_slice_counts(patients: list[Path], slice_counts: dict[str, int]):
        names = sorted(p.name for p in patients)
        return candidate_slice_counts_from_names(names, slice_counts)

    def candidate_slice_counts_from_names(names: list[str], slice_counts: dict[str, int]):
        rng = random.Random(42)
        rng.shuffle(names)
        n = len(names)
        split_names = {
            "train": names[:int(n * 0.8)],
            "val": names[int(n * 0.8):int(n * 0.9)],
            "test": names[int(n * 0.9):],
        }
        counts = {}
        for split, split_patients in split_names.items():
            counts[split] = sum(slice_counts.get(name, 0) for name in split_patients)
        counts["total"] = sum(counts.values())
        counts["patients"] = n
        return counts

    def split_count_score(counts: dict, target: dict):
        return sum(abs(counts[k] - target[k]) for k in ("train", "val", "test", "total"))

    def partial_candidates():
        data_root = Path("/data")
        if not data_root.exists():
            return {}
        direct = [p for p in data_root.iterdir() if valid_patient(p)]
        sorted_direct = sorted(direct, key=lambda p: p.name)
        sorted_names = [p.name for p in sorted_direct]
        slice_root = Path(SLICE_DIR)
        slice_counts = {
            name: len(list((slice_root / name).glob("*.npz")))
            for name in sorted_names
        }
        target = {"train": 11169, "val": 1259, "test": 1234, "total": 13662}
        best_windows = []
        if len(sorted_names) >= 642:
            for start in range(0, len(sorted_names) - 642 + 1):
                counts = candidate_slice_counts_from_names(sorted_names[start:start + 642], slice_counts)
                best_windows.append({
                    "start": start,
                    "first": sorted_names[start],
                    "last": sorted_names[start + 641],
                    "score": split_count_score(counts, target),
                    **counts,
                })
            best_windows = sorted(best_windows, key=lambda x: x["score"])[:5]
        persisted_split_head = None
        split_path = Path("/checkpoints/splits.json")
        if split_path.exists():
            splits = json.loads(split_path.read_text())
            split_heads = {
                "train": [Path(p).name for p in splits.get("train", [])[:513]],
                "val": [Path(p).name for p in splits.get("val", [])[:64]],
                "test": [Path(p).name for p in splits.get("test", [])[:65]],
            }
            persisted_split_head = {
                split: sum(slice_counts.get(name, 0) for name in names)
                for split, names in split_heads.items()
            }
            persisted_split_head["total"] = sum(persisted_split_head.values())
            persisted_split_head["patients"] = sum(len(names) for names in split_heads.values())
            persisted_split_head["score"] = split_count_score(persisted_split_head, target)
        return {
            "direct_iterdir_head_642": candidate_slice_counts(direct[:642], slice_counts) if len(direct) >= 642 else None,
            "direct_sorted_head_642": candidate_slice_counts(sorted_direct[:642], slice_counts) if len(sorted_direct) >= 642 else None,
            "direct_sorted_tail_642": candidate_slice_counts(sorted_direct[-642:], slice_counts) if len(sorted_direct) >= 642 else None,
            "persisted_split_head_513_64_65": persisted_split_head,
            "best_sorted_windows_for_logged_642": best_windows,
        }

    def manifest_count(path: Path):
        manifest = path / "manifest.json"
        if manifest.exists():
            try:
                return len(json.loads(manifest.read_text()))
            except Exception:
                return "invalid_manifest"
        return None

    def metadata_count(path: Path):
        metadata = path / "metadata.json"
        if metadata.exists():
            try:
                return len(json.loads(metadata.read_text()))
            except Exception:
                return "invalid_metadata"
        return None

    def exists_size(path: Path):
        return {"exists": path.exists(), "size_bytes": path.stat().st_size if path.exists() and path.is_file() else None}

    slices = Path(SLICE_DIR)
    state = {
        "data": {
            "/data": count_patients(Path("/data")),
            "/data_direct": direct_patient_count(Path("/data")),
            "/data/TrainingData": count_patients(Path("/data/TrainingData")),
            "/data/BraTS2021_Training_Data": count_patients(Path("/data/BraTS2021_Training_Data")),
            "/data/brats_zip_parts_count": len(list(Path("/data/brats_zip_parts").glob("part_*"))) if Path("/data/brats_zip_parts").exists() else 0,
        },
        "slices": slice_dir_summary(slices),
        "slices_partial_tcia": slice_dir_summary(Path("/checkpoints/slices_partial_tcia")),
        "splits": {
            "default": split_summary(Path("/checkpoints/splits.json")),
            "partial": split_summary(Path("/checkpoints/splits_partial_tcia.json")),
        },
        "partial_candidate_slice_counts": partial_candidates(),
        "checkpoints": {
            "splits_json": exists_size(Path("/checkpoints/splits.json")),
            "splits_partial_tcia_json": exists_size(Path("/checkpoints/splits_partial_tcia.json")),
            "nnunet_best": exists_size(Path("/checkpoints/nnunet_best.pth")),
            "nnunet_partial_best": exists_size(Path("/checkpoints/nnunet_partial_best.pth")),
            "pixel_dit_best": exists_size(Path("/checkpoints/pixel_dit_best.pth")),
            "pixel_dit_partial_best": exists_size(Path("/checkpoints/pixel_dit_partial_best.pth")),
            "pixel_dit_last": exists_size(Path("/checkpoints/pixel_dit_last.pth")),
            "dit_baseline_best": exists_size(Path("/checkpoints/dit_baseline_best.pth")),
        },
        "coarse_cache": {
            split: manifest_count(Path("/checkpoints/coarse_cache") / split)
            for split in ("train", "val", "test")
        },
        "coarse_metadata": {
            split: metadata_count(Path("/checkpoints/coarse_cache") / split)
            for split in ("train", "val", "test")
        },
        "latent_cache": {
            split: manifest_count(Path("/checkpoints/latent_cache") / split)
            for split in ("train", "val", "test")
        },
    }
    return json.dumps(state, indent=2)


@app.function(cpu=16, memory=48_000, timeout=7_200, volumes=VOLS)
def preprocess_slices(cache_split: str = "/checkpoints/splits.json"):
    """Step 0 — Convert NIfTI volumes to 2D .npz slices (~20-30 min, run once)."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "scripts/preprocess_slices.py",
        "--data_dir",    "/data",
        "--out_dir",     SLICE_DIR,
        "--cache_split", cache_split,
        "--num_workers", "16",
    ], check=True, cwd="/root/seg_dit")
    ckpt_vol.commit()
    return "Preprocessing complete"


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=86_400, volumes=VOLS)
def train_nnunet(
    epochs: int = 100,
    batch_size: int = 16,
    cache_split: str = "/checkpoints/splits.json",
):
    """Step 1 — Train nnU-Net-lite coarse segmenter (~3-5h)."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "scripts/train_nnunet.py",
        "--data_dir",    "/data",
        "--slice_dir",   SLICE_DIR,
        "--epochs",      str(epochs),
        "--batch_size",  str(batch_size),
        "--ckpt_dir",    "/checkpoints",
        "--cache_split", cache_split,
        "--device",      "cuda",
        "--num_workers", "8",
        "--no_wandb",
    ], check=True, cwd="/root/seg_dit")
    ckpt_vol.commit()
    return "nnU-Net-lite training complete"


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=7_200, volumes=VOLS)
def precompute_latents(
    batch_size: int = 32,
    cache_split: str = "/checkpoints/splits.json",
    cache_dir: str = "/checkpoints/latent_cache",
):
    """Step 2 — Cache VAE latents + coarse masks to disk (~20-30 min)."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "scripts/precompute_latents.py",
        "--data_dir",    "/data",
        "--nnunet_ckpt", "/checkpoints/nnunet_best.pth",
        "--cache_dir",   cache_dir,
        "--cache_split", cache_split,
        "--batch_size",  str(batch_size),
        "--device",      "cuda",
        "--num_workers", "8",
    ], check=True, cwd="/root/seg_dit")
    ckpt_vol.commit()
    return "Latent precompute complete"


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=7_200, volumes=VOLS)
def precompute_coarse(
    batch_size: int = 32,
    cache_split: str = "/checkpoints/splits.json",
    cache_dir: str = "/checkpoints/coarse_cache",
):
    """Step 2b — Cache full-resolution nnU-Net coarse masks for Pixel-DiT."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "scripts/precompute_coarse_masks.py",
        "--data_dir",     "/data",
        "--slice_dir",    SLICE_DIR,
        "--nnunet_ckpt",  "/checkpoints/nnunet_best.pth",
        "--cache_dir",    cache_dir,
        "--cache_split",  cache_split,
        "--batch_size",   str(batch_size),
        "--device",       "cuda",
        "--num_workers",  "8",
    ], check=True, cwd="/root/seg_dit")
    ckpt_vol.commit()
    return "Coarse-mask precompute complete"


@app.function(cpu=8, memory=16_000, timeout=7_200, volumes=VOLS)
def build_coarse_metadata(cache_dir: str = "/checkpoints/coarse_cache"):
    """Build coarse-cache metadata sidecars so Pixel-DiT startup avoids thousands of torch.load calls."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "-u", "scripts/build_coarse_cache_metadata.py",
        "--cache_dir", cache_dir,
        "--splits", "train,val,test",
        "--num_workers", "8",
    ], check=True, cwd="/root/seg_dit")
    ckpt_vol.commit()
    return "Coarse-cache metadata build complete"


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=86_400, volumes=VOLS)
def train_dit_baseline(
    epochs: int = 100,
    batch_size: int = 4,
    cache_split: str = "/checkpoints/splits.json",
    latent_cache: str = "/checkpoints/latent_cache",
):
    """Step 3 — Train Standard DiT baseline using cached latents (~3-4h)."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "scripts/train_dit_baseline.py",
        "--data_dir",     "/data",
        "--nnunet_ckpt",  "/checkpoints/nnunet_best.pth",
        "--latent_cache", latent_cache,
        "--cache_split",  cache_split,
        "--epochs",       str(epochs),
        "--batch_size",   str(batch_size),
        "--ckpt_dir",     "/checkpoints",
        "--device",       "cuda",
        "--num_workers",  "8",
        "--no_wandb",
    ], check=True, cwd="/root/seg_dit")
    ckpt_vol.commit()
    return "Standard DiT training complete"


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=86_400, volumes=VOLS)
def train_pixel_dit(
    epochs: int = 25,
    batch_size: int = 4,
    patch_size: int = 4,
    hidden_size: int = 256,
    depth: int = 6,
    num_heads: int = 8,
    num_inference_steps: int = 20,
    val_max_batches: int = 30,
    pred_threshold: float = 0.0,
    low_t_prob: float = 0.0,
    low_t_max: float = 0.25,
    cache_split: str = "/checkpoints/splits.json",
    coarse_cache: str = "/checkpoints/coarse_cache",
):
    """Step 4 — Train Pixel-DiT MVP using cached coarse masks."""
    import subprocess, sys
    from pathlib import Path

    for pattern in ("pixel_dit_best.pth", "pixel_dit_last.pth", "pixel_dit_epoch*.pth"):
        for ckpt in Path("/checkpoints").glob(pattern):
            ckpt.unlink()

    subprocess.run([
        sys.executable, "-u", "scripts/train_pixel_dit.py",
        "--data_dir",      "/data",
        "--slice_dir",     SLICE_DIR,
        "--coarse_cache",  coarse_cache,
        "--cache_split",   cache_split,
        "--epochs",        str(epochs),
        "--batch_size",    str(batch_size),
        "--patch_size",    str(patch_size),
        "--hidden_size",   str(hidden_size),
        "--depth",         str(depth),
        "--num_heads",     str(num_heads),
        "--num_inference_steps", str(num_inference_steps),
        "--val_max_batches", str(val_max_batches),
        "--pred_threshold", str(pred_threshold),
        "--low_t_prob",    str(low_t_prob),
        "--low_t_max",     str(low_t_max),
        "--ckpt_dir",      "/checkpoints",
        "--device",        "cuda",
        "--num_workers",   "8",
        "--no_wandb",
    ], check=True, cwd="/root/seg_dit")
    ckpt_vol.commit()
    return "Pixel-DiT training complete"


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=14_400, volumes=VOLS)
def eval_pixel_dit(
    pixel_ckpt: str = "/checkpoints/pixel_dit_best.pth",
    eval_split: str = "val",
    batch_size: int = 4,
    patch_size: int = 4,
    hidden_size: int = 256,
    depth: int = 6,
    num_heads: int = 8,
    num_inference_steps: int = 100,
    pred_threshold: float = 0.5,
    cache_split: str = "/checkpoints/splits.json",
    coarse_cache: str = "/checkpoints/coarse_cache",
):
    """Evaluate Pixel-DiT against cached nnU-Net coarse identity metrics."""
    import subprocess, sys
    from pathlib import Path

    log_path = Path(f"/checkpoints/pixel_dit_eval_{eval_split}.log")
    cmd = [
        sys.executable, "-u", "scripts/train_pixel_dit.py",
        "--data_dir",      "/data",
        "--slice_dir",     SLICE_DIR,
        "--coarse_cache",  coarse_cache,
        "--cache_split",   cache_split,
        "--ckpt_dir",      "/checkpoints",
        "--pixel_ckpt",    pixel_ckpt,
        "--eval_only",
        "--eval_split",    eval_split,
        "--batch_size",    str(batch_size),
        "--patch_size",    str(patch_size),
        "--hidden_size",   str(hidden_size),
        "--depth",         str(depth),
        "--num_heads",     str(num_heads),
        "--num_inference_steps", str(num_inference_steps),
        "--pred_threshold", str(pred_threshold),
        "--device",        "cuda",
        "--num_workers",   "8",
        "--no_wandb",
    ]
    with open(log_path, "w") as log_f:
        subprocess.run(cmd, check=True, cwd="/root/seg_dit", stdout=log_f, stderr=subprocess.STDOUT)
    ckpt_vol.commit()
    text = log_path.read_text()
    print(text[-4000:])
    return f"Pixel-DiT eval complete: {log_path}"


# ─────────────────────────────────────────────────────────────

@app.local_entrypoint()
def main(
    task: str = "nnunet",
    epochs: int = 0,
    batch_size: int = 0,
    patch_size: int = 4,
    hidden_size: int = 256,
    depth: int = 6,
    num_heads: int = 8,
    num_inference_steps: int = 0,
    val_max_batches: int = 30,
    pred_threshold: float = 0.0,
    low_t_prob: float = 0.0,
    low_t_max: float = 0.25,
    pixel_ckpt: str = "/checkpoints/pixel_dit_best.pth",
    eval_split: str = "val",
    cache_split: str = "/checkpoints/splits.json",
    coarse_cache: str = "/checkpoints/coarse_cache",
):
    """
    task: unit_tests | extract_zip | extract_zip_parts | inspect_data | inspect_state |
          preprocess | nnunet | nnunet_smoke | precompute | precompute_coarse |
          build_coarse_metadata | dit_baseline | pixel_dit | pixel_eval |
          pixel_dit_full | pixel_all | all
    """
    def _spawn(label, fn, **kwargs):
        call = fn.spawn(**kwargs)
        print(f"Spawned {label}: {call.object_id}")
        try:
            print(f"Dashboard: {call.get_dashboard_url()}")
        except Exception:
            pass
        return call

    if task == "unit_tests":
        print(unit_tests.remote())

    elif task == "extract_zip":
        print(extract_brats_zip.remote())

    elif task == "extract_zip_parts":
        print(extract_brats_zip_parts.remote())

    elif task == "inspect_data":
        print(inspect_data.remote())

    elif task == "inspect_state":
        print(inspect_state.remote())

    elif task == "preprocess":
        print(preprocess_slices.remote(cache_split=cache_split))

    elif task == "nnunet":
        _spawn("nnunet", train_nnunet,
            epochs=epochs or 100,
            batch_size=batch_size or 16,
            cache_split=cache_split,
        )

    elif task == "nnunet_smoke":
        print(train_nnunet.remote(
            epochs=2,
            batch_size=batch_size or 16,
            cache_split=cache_split,
        ))

    elif task == "precompute":
        print(precompute_latents.remote(cache_split=cache_split))

    elif task == "precompute_coarse":
        print(precompute_coarse.remote(
            cache_split=cache_split,
            cache_dir=coarse_cache,
        ))

    elif task == "build_coarse_metadata":
        _spawn("build_coarse_metadata", build_coarse_metadata, cache_dir=coarse_cache)

    elif task == "dit_baseline":
        _spawn("dit_baseline", train_dit_baseline,
            epochs=epochs or 100,
            batch_size=batch_size or 4,
            cache_split=cache_split,
        )

    elif task == "pixel_dit":
        _spawn("pixel_dit", train_pixel_dit,
            epochs=epochs or 25,
            batch_size=batch_size or 4,
            patch_size=patch_size,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            num_inference_steps=num_inference_steps or 20,
            val_max_batches=val_max_batches,
            pred_threshold=pred_threshold,
            low_t_prob=low_t_prob,
            low_t_max=low_t_max,
            cache_split=cache_split,
            coarse_cache=coarse_cache,
        )

    elif task == "pixel_eval":
        _spawn("pixel_eval", eval_pixel_dit,
            pixel_ckpt=pixel_ckpt,
            eval_split=eval_split,
            batch_size=batch_size or 4,
            patch_size=patch_size,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            num_inference_steps=num_inference_steps or 100,
            pred_threshold=pred_threshold,
            cache_split=cache_split,
            coarse_cache=coarse_cache,
        )

    elif task == "pixel_dit_full":
        _spawn("pixel_dit_full", train_pixel_dit,
            epochs=epochs or 100,
            batch_size=batch_size or 4,
            patch_size=patch_size,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            num_inference_steps=num_inference_steps or 20,
            val_max_batches=val_max_batches,
            pred_threshold=pred_threshold,
            low_t_prob=low_t_prob,
            low_t_max=low_t_max,
            cache_split=cache_split,
            coarse_cache=coarse_cache,
        )

    elif task == "pixel_all":
        print("Step 1/2: Precomputing coarse masks...")
        print(precompute_coarse.remote(
            cache_split=cache_split,
            cache_dir=coarse_cache,
        ))
        print("Step 2/2: Training Pixel-DiT...")
        print(train_pixel_dit.remote(
            epochs=epochs or 25,
            batch_size=batch_size or 4,
            patch_size=patch_size,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            num_inference_steps=num_inference_steps or 20,
            val_max_batches=val_max_batches,
            pred_threshold=pred_threshold,
            low_t_prob=low_t_prob,
            low_t_max=low_t_max,
            cache_split=cache_split,
            coarse_cache=coarse_cache,
        ))

    elif task == "all":
        print("Step 0/4: Preprocessing slices...")
        print(preprocess_slices.remote(cache_split=cache_split))
        print("Step 1/4: Training nnU-Net-lite...")
        print(train_nnunet.remote(
            epochs=epochs or 100,
            batch_size=batch_size or 16,
            cache_split=cache_split,
        ))
        print("Step 2/4: Precomputing VAE latents...")
        print(precompute_latents.remote(cache_split=cache_split))
        print("Step 3/4: Training Standard DiT baseline...")
        print(train_dit_baseline.remote(
            epochs=epochs or 100,
            batch_size=batch_size or 4,
            cache_split=cache_split,
        ))
        print("Step 4/4: Precomputing coarse masks and training Pixel-DiT...")
        print(precompute_coarse.remote(
            cache_split=cache_split,
            cache_dir=coarse_cache,
        ))
        print(train_pixel_dit.remote(
            epochs=25,
            batch_size=4,
            depth=depth,
            num_heads=num_heads,
            num_inference_steps=num_inference_steps or 20,
            val_max_batches=val_max_batches,
            pred_threshold=pred_threshold,
            low_t_prob=low_t_prob,
            low_t_max=low_t_max,
            cache_split=cache_split,
            coarse_cache=coarse_cache,
        ))

    else:
        raise ValueError(
            f"Unknown task: {task}. Options: unit_tests | extract_zip | extract_zip_parts | "
            "inspect_data | inspect_state | preprocess | nnunet | nnunet_smoke | precompute | "
            "precompute_coarse | build_coarse_metadata | dit_baseline | pixel_dit | "
            "pixel_eval | pixel_dit_full | pixel_all | all"
        )
