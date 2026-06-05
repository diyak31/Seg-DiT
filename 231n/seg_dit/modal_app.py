"""
modal_app.py — Run baseline training on Modal A100.

Usage:
    modal volume put brats2021 /path/to/BraTS2021_Training_Data.tar BraTS2021_Training_Data.tar
    modal run modal_app.py --task extract_tar
    modal volume put -f brats2021 part_000 /brats_zip_parts/part_000
    modal run modal_app.py --task extract_zip_parts
    modal run modal_app.py --task preprocess
    modal run modal_app.py --task nnunet
    modal run modal_app.py --task pixel_refine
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


def _wait_for_checkpoint(path, timeout_s: int = 7200, poll_s: int = 30, label: str | None = None):
    """Poll checkpoint volume until a shared artifact appears (parallel et_stack runs)."""
    import time
    from pathlib import Path

    p = Path(path)
    label = label or str(p)
    deadline = time.time() + timeout_s
    while not p.exists():
        if time.time() > deadline:
            raise TimeoutError(f"Timed out waiting for {label}")
        print(f"[wait] {label} not ready; retry in {poll_s}s...")
        time.sleep(poll_s)
        ckpt_vol.reload()


def _hybrid_pixel_ckpt(pixel_ckpt: str) -> str:
    """ET-stack hybrid defaults to v1 ET-best unless user passes a different --pixel-ckpt."""
    default = "/checkpoints/pixel_dit_et_v2_best.pth"
    if pixel_ckpt in (default, ""):
        return "/checkpoints/pixel_dit_et_best.pth"
    return pixel_ckpt


def _resolve_pixel_ckpt(pixel_ckpt: str) -> str:
    """Pick first existing Pixel-DiT ET checkpoint on the volume."""
    from pathlib import Path

    requested = Path(pixel_ckpt)
    if requested.exists():
        return str(requested)
    fallbacks = [
        "/checkpoints/pixel_dit_et_best.pth",
        "/checkpoints/pixel_dit_et_v2_best.pth",
        "/checkpoints/pixel_dit_et_epoch20.pth",
        "/checkpoints/pixel_dit_et_epoch15.pth",
        "/checkpoints/pixel_dit_et_epoch10.pth",
        "/checkpoints/pixel_dit_et_epoch5.pth",
    ]
    for path in fallbacks:
        if Path(path).exists():
            print(f"[pixel-ckpt] Using {path} (requested {pixel_ckpt} missing)")
            return path
    raise FileNotFoundError(
        f"No Pixel-DiT checkpoint found. Requested {pixel_ckpt}. "
        f"Tried: {fallbacks}"
    )


def _pixel_ckpt_stem(refine_mode: str, ckpt_tag: str) -> str:
    tag = (ckpt_tag or "").strip()
    if refine_mode == "et_only":
        return f"pixel_dit_et_{tag}" if tag else "pixel_dit_et"
    return f"pixel_dit_{tag}" if tag else "pixel_dit"


def _stream_subprocess(cmd: list[str], log_path: str, cwd: str = "/root/seg_dit", append_log: bool = False) -> int:
    """Stream child stdout to Modal logs and a checkpoint-volume log file."""
    import subprocess
    from pathlib import Path

    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append_log else "w"
    with open(path, mode, encoding="utf-8") as log_f:
        log_f.write(f"\n--- train start ---\n")
        log_f.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            log_f.write(line)
            log_f.flush()
            if line.startswith("Epoch "):
                ckpt_vol.commit()
        return proc.wait()
SLICE_DIR = "/checkpoints/slices"


# ─────────────────────────────────────────────────────────────

@app.function(cpu=4, memory=16_000, timeout=1_800)
def unit_tests():
    """Run local smoke tests inside the Modal image without requiring data volumes."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "-m", "unittest", "test_pixel_dit_mvp.py", "test_et_stack_mvp.py",
    ], check=True, cwd="/root/seg_dit")
    return "Modal unit tests complete"


@app.function(cpu=8, memory=24_000, timeout=14_400, volumes=VOLS)
def extract_brats_tar(tar_path: str = "/data/BraTS2021_Training_Data.tar"):
    """Extract uploaded BraTS2021_Training_Data.tar into /data."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "scripts/extract_brats_tar.py",
        "--tar_path", tar_path,
        "--dest", "/data",
    ], check=True, cwd="/root/seg_dit")
    data_vol.commit()
    return "BraTS training tar extraction complete"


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
            "pixel_dit_et_best": exists_size(Path("/checkpoints/pixel_dit_et_best.pth")),
            "pixel_dit_et_v2_best": exists_size(Path("/checkpoints/pixel_dit_et_v2_best.pth")),
            "roi_et_best": exists_size(Path("/checkpoints/roi_et_best.pth")),
            "et_thresholds_json": exists_size(Path("/checkpoints/et_thresholds.json")),
            "et_stack_eval_val_log": exists_size(Path("/checkpoints/et_stack_eval_val.log")),
            "et_stack_dit_eval_val_log": exists_size(Path("/checkpoints/et_stack_dit_eval_val.log")),
            "pixel_dit_partial_best": exists_size(Path("/checkpoints/pixel_dit_partial_best.pth")),
            "pixel_dit_last": exists_size(Path("/checkpoints/pixel_dit_last.pth")),
            "pixel_dit_et_last": exists_size(Path("/checkpoints/pixel_dit_et_last.pth")),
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
        "--overwrite",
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
        "--overwrite",
    ], check=True, cwd="/root/seg_dit")
    ckpt_vol.commit()
    return "Coarse-cache metadata build complete"


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=7_200, volumes=VOLS)
def verify_coarse_teacher(
    nnunet_ckpt: str = "/checkpoints/nnunet_best.pth",
    coarse_cache: str = "/checkpoints/coarse_cache",
    cache_split: str = "/checkpoints/splits.json",
    min_coarse_et_dice: float = 0.88,
):
    """Verify coarse_cache matches nnunet_best.pth and val Dice_ET meets floor."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "-u", "scripts/train_pixel_dit.py",
        "--data_dir",     "/data",
        "--slice_dir",    SLICE_DIR,
        "--coarse_cache", coarse_cache,
        "--cache_split",  cache_split,
        "--nnunet_ckpt",  nnunet_ckpt,
        "--min_coarse_et_dice", str(min_coarse_et_dice),
        "--coarse_verify_max_batches", "-1",
        "--verify_coarse_only",
        "--device",       "cuda",
        "--num_workers",  "8",
        "--no_wandb",
    ], check=True, cwd="/root/seg_dit")
    return "Coarse teacher verification passed"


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
    epochs: int = 50,
    batch_size: int = 4,
    patch_size: int = 4,
    hidden_size: int = 256,
    depth: int = 6,
    num_heads: int = 8,
    flow_path: str = "coarse_to_gt",
    num_inference_steps: int = 1,
    val_max_batches: int = -1,
    mask_threshold: float = 0.5,
    anchor_weight: float = 0.35,
    coarse_t_max: float = 1.0,
    min_refine_dice_et: float = 0.001,
    max_wt_dice_drop: float = 0.015,
    refine_mode: str = "et_only",
    residual_scales: str = "0.35,0.6,1.0",
    et_residual_scale: float = 1.0,
    pred_target: str = "x",
    flow_weight: float = 0.05,
    flow_t_max: float = 0.5,
    x_mse_weight: float = 0.25,
    coarse_preserve_weight: float = 0.5,
    et_channel_weight: float = 3.0,
    bce_weight: float = 0.75,
    dice_weight: float = 1.0,
    boundary_weight: float = 0.25,
    low_t_prob: float = 1.0,
    low_t_max: float = 0.05,
    t_train_max: float = 0.05,
    et_weight: float = 5.0,
    hard_slice_power: float = 2.0,
    boundary_band_weight: float = 0.50,
    mri_channels: int = 6,
    ckpt_tag: str = "v2",
    hard_slice_eval_threshold: float = 0.70,
    lr: float = 5e-5,
    cache_split: str = "/checkpoints/splits.json",
    coarse_cache: str = "/checkpoints/coarse_cache",
    resume_from: str = "",
    nnunet_ckpt: str = "/checkpoints/nnunet_best.pth",
    min_coarse_et_dice: float = 0.88,
    skip_coarse_verify: bool = False,
    keep_existing_ckpts: bool = True,
    clear_stem_ckpts: bool = False,
):
    """Step 4 — Train Pixel-DiT MVP using cached coarse masks."""
    import subprocess, sys
    from pathlib import Path

    tag = (ckpt_tag or "").strip()
    if refine_mode == "et_only":
        stem = f"pixel_dit_et_{tag}" if tag else "pixel_dit_et"
    else:
        stem = f"pixel_dit_{tag}" if tag else "pixel_dit"

    if not resume_from:
        if clear_stem_ckpts and not keep_existing_ckpts:
            patterns = (f"{stem}_best.pth", f"{stem}_last.pth", f"{stem}_epoch*.pth")
            for pattern in patterns:
                for ckpt in Path("/checkpoints").glob(pattern):
                    ckpt.unlink()
        else:
            print(
                f"[pixel-dit] Keeping all existing checkpoints; saving to {stem}_*.pth"
            )

    cmd = [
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
        "--flow_path",     flow_path,
        "--num_inference_steps", str(num_inference_steps),
        "--val_max_batches", str(val_max_batches),
        "--mask_threshold", str(mask_threshold),
        "--anchor_weight", str(anchor_weight),
        "--coarse_t_max",  str(coarse_t_max),
        "--min_refine_dice_et", str(min_refine_dice_et),
        "--max_wt_dice_drop", str(max_wt_dice_drop),
        "--refine_mode",   refine_mode,
        "--residual_scales", residual_scales,
        "--et_residual_scale", str(et_residual_scale),
        "--pred_target",   pred_target,
        "--flow_weight",   str(flow_weight),
        "--flow_t_max",    str(flow_t_max),
        "--x_mse_weight",  str(x_mse_weight),
        "--coarse_preserve_weight", str(coarse_preserve_weight),
        "--et_channel_weight", str(et_channel_weight),
        "--bce_weight",    str(bce_weight),
        "--dice_weight",   str(dice_weight),
        "--boundary_weight", str(boundary_weight),
        "--low_t_prob",    str(low_t_prob),
        "--low_t_max",     str(low_t_max),
        "--t_train_max",   str(t_train_max),
        "--et_weight",     str(et_weight),
        "--hard_slice_power", str(hard_slice_power),
        "--boundary_band_weight", str(boundary_band_weight),
        "--mri_channels",  str(mri_channels),
        "--ckpt_tag",      ckpt_tag,
        "--hard_slice_eval_threshold", str(hard_slice_eval_threshold),
        "--lr",            str(lr),
        "--nnunet_ckpt",   nnunet_ckpt,
        "--min_coarse_et_dice", str(min_coarse_et_dice),
        "--coarse_verify_max_batches", "-1",
        "--ckpt_dir",      "/checkpoints",
        "--device",        "cuda",
        "--num_workers",   "8",
        "--no_wandb",
    ]
    if skip_coarse_verify:
        cmd.append("--skip_coarse_verify")
    if resume_from:
        cmd.extend(["--resume_from", resume_from])
    log_path = f"/checkpoints/{stem}_train.log"
    print(f"[pixel-dit] Streaming logs to {log_path}", flush=True)
    rc = _stream_subprocess(cmd, log_path)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    ckpt_vol.commit()
    return "Pixel-DiT training complete"


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=86_400, volumes=VOLS)
def train_pixel_dit_v2(
    epochs: int = 50,
    batch_size: int = 4,
    cache_split: str = "/checkpoints/splits.json",
    coarse_cache: str = "/checkpoints/coarse_cache",
    resume_from: str = "",
    **train_kwargs,
):
    """
    v2 pipeline in one Modal job: refresh coarse_et_dice metadata, then train.
    Saves to pixel_dit_et_v2_*.pth — never deletes pixel_dit_et_* legacy ckpts.
    """
    import subprocess, sys
    print("[pixel-dit-v2] Step 1/2: Refreshing coarse-cache metadata...")
    subprocess.run([
        sys.executable, "-u", "scripts/build_coarse_cache_metadata.py",
        "--cache_dir", coarse_cache,
        "--splits", "train,val,test",
        "--num_workers", "8",
        "--overwrite",
    ], check=True, cwd="/root/seg_dit")
    ckpt_vol.commit()
    print("[pixel-dit-v2] Step 2/2: Training...")
    return train_pixel_dit.local(
        epochs=epochs,
        batch_size=batch_size,
        cache_split=cache_split,
        coarse_cache=coarse_cache,
        resume_from=resume_from,
        refine_mode="et_only",
        ckpt_tag="v2",
        keep_existing_ckpts=True,
        clear_stem_ckpts=False,
        **train_kwargs,
    )


@app.function(cpu=1, memory=512, timeout=86_400, volumes=VOLS)
def tail_train_log(
    log_name: str = "pixel_dit_et_v2_train.log",
    poll_sec: float = 10.0,
):
    """Poll training log on the checkpoint volume (for a second terminal)."""
    import time
    from pathlib import Path

    path = Path("/checkpoints") / log_name
    pos = 0
    print(f"[tail] Watching {path} every {poll_sec}s", flush=True)
    while True:
        ckpt_vol.reload()
        if path.exists():
            with open(path, encoding="utf-8") as f:
                f.seek(pos)
                chunk = f.read()
                if chunk:
                    print(chunk, end="", flush=True)
                    pos = f.tell()
        time.sleep(poll_sec)


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=86_400, volumes=VOLS)
def resume_pixel_dit(
    resume_from: str = "/checkpoints/pixel_dit_best.pth",
    epochs: int = 50,
    batch_size: int = 4,
    cache_split: str = "/checkpoints/splits.json",
    coarse_cache: str = "/checkpoints/coarse_cache",
    **train_kwargs,
):
    """Resume Pixel-DiT without deleting existing checkpoints."""
    return train_pixel_dit.remote(
        epochs=epochs,
        batch_size=batch_size,
        cache_split=cache_split,
        coarse_cache=coarse_cache,
        resume_from=resume_from,
        keep_existing_ckpts=True,
        clear_stem_ckpts=False,
        **train_kwargs,
    )


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=86_400, volumes=VOLS)
def finetune_pixel_dit_et(
    resume_from: str = "/checkpoints/pixel_dit_et_epoch15.pth",
    epochs: int = 40,
    batch_size: int = 4,
    cache_split: str = "/checkpoints/splits.json",
    coarse_cache: str = "/checkpoints/coarse_cache",
):
    """
    ET-focused finetune: resume from epoch-15 ckpt, run epochs 16–40 (25 steps).
    Looser ET edit room; WT/TC still constrained.
    """
    return train_pixel_dit.remote(
        resume_from=resume_from,
        epochs=epochs,
        batch_size=batch_size,
        cache_split=cache_split,
        coarse_cache=coarse_cache,
        keep_existing_ckpts=True,
        clear_stem_ckpts=False,
        refine_mode="et_only",
        lr=2e-5,
        et_residual_scale=1.25,
        coarse_preserve_weight=0.35,
        et_channel_weight=4.0,
        anchor_weight=0.35,
        flow_weight=0.05,
        flow_t_max=0.5,
        x_mse_weight=0.25,
        bce_weight=0.75,
        dice_weight=1.0,
        boundary_weight=0.25,
        low_t_prob=0.75,
        low_t_max=0.2,
        num_inference_steps=1,
        val_max_batches=-1,
        min_refine_dice_et=0.001,
        max_wt_dice_drop=0.015,
        skip_coarse_verify=True,
    )


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=14_400, volumes=VOLS)
def eval_pixel_dit(
    pixel_ckpt: str = "/checkpoints/pixel_dit_et_v2_best.pth",
    refine_mode: str = "et_only",
    et_residual_scale: float = 1.0,
    eval_split: str = "val",
    batch_size: int = 4,
    patch_size: int = 4,
    hidden_size: int = 256,
    depth: int = 6,
    num_heads: int = 8,
    flow_path: str = "coarse_to_gt",
    num_inference_steps: int = 1,
    mask_threshold: float = 0.5,
    residual_scales: str = "0.35,0.6,1.0",
    coarse_t_max: float = 1.0,
    min_refine_dice_et: float = 0.001,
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
        "--flow_path",     flow_path,
        "--num_inference_steps", str(num_inference_steps),
        "--mask_threshold", str(mask_threshold),
        "--refine_mode",   refine_mode,
        "--residual_scales", residual_scales,
        "--et_residual_scale", str(et_residual_scale),
        "--coarse_t_max",  str(coarse_t_max),
        "--nnunet_ckpt",   "/checkpoints/nnunet_best.pth",
        "--device",        "cuda",
        "--num_workers",   "8",
        "--mri_channels",  "6",
        "--hard_slice_eval_threshold", "0.70",
        "--no_wandb",
    ]
    with open(log_path, "w") as log_f:
        subprocess.run(cmd, check=True, cwd="/root/seg_dit", stdout=log_f, stderr=subprocess.STDOUT)
    ckpt_vol.commit()
    text = log_path.read_text()
    print(text[-4000:])
    return f"Pixel-DiT eval complete: {log_path}"


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=7_200, volumes=VOLS)
def calibrate_et_thresholds(
    nnunet_ckpt: str = "/checkpoints/nnunet_best.pth",
    thresholds_out: str = "/checkpoints/et_thresholds.json",
    cache_split: str = "/checkpoints/splits.json",
):
    """Phase 1a: full-val nnU-Net + TTA + ET threshold sweep."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "-u", "scripts/eval_nnunet_full.py",
        "--nnunet_ckpt", nnunet_ckpt,
        "--cache_split", cache_split,
        "--tta", "--calibrate",
        "--thresholds_out", thresholds_out,
        "--device", "cuda",
        "--num_workers", "8",
    ], check=True, cwd="/root/seg_dit")
    ckpt_vol.commit()
    return f"ET thresholds saved to {thresholds_out}"


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=86_400, volumes=VOLS)
def train_roi_et(
    epochs: int = 40,
    batch_size: int = 16,
    coarse_cache: str = "/checkpoints/coarse_cache",
    cache_split: str = "/checkpoints/splits.json",
    ckpt_dir: str = "/checkpoints",
):
    """Phase 2: train gated ROI ET U-Net refiner."""
    import subprocess, sys
    log_path = f"{ckpt_dir}/roi_et_train.log"
    cmd = [
        sys.executable, "-u", "scripts/train_roi_et.py",
        "--coarse_cache", coarse_cache,
        "--cache_split", cache_split,
        "--ckpt_dir", ckpt_dir,
        "--epochs", str(epochs),
        "--batch_size", str(batch_size),
        "--device", "cuda",
        "--num_workers", "8",
    ]
    rc = _stream_subprocess(cmd, log_path)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    ckpt_vol.commit()
    return f"ROI ET training complete: {ckpt_dir}/roi_et_best.pth"


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=14_400, volumes=VOLS)
def eval_et_stack(
    coarse_cache: str = "/checkpoints/coarse_cache",
    roi_ckpt: str = "/checkpoints/roi_et_best.pth",
    thresholds: str = "/checkpoints/et_thresholds.json",
    eval_split: str = "val",
    cache_split: str = "/checkpoints/splits.json",
    no_roi: bool = False,
):
    """Evaluate full ET stack (TTA + thresholds + optional ROI)."""
    import subprocess, sys
    from pathlib import Path
    log_path = Path(f"/checkpoints/et_stack_eval_{eval_split}.log")
    cmd = [
        sys.executable, "-u", "scripts/eval_et_pipeline.py",
        "--coarse_cache", coarse_cache,
        "--roi_ckpt", roi_ckpt,
        "--thresholds", thresholds,
        "--eval_split", eval_split,
        "--cache_split", cache_split,
        "--device", "cuda",
        "--num_workers", "8",
    ]
    if no_roi:
        cmd.append("--no_roi")
    with open(log_path, "w") as log_f:
        subprocess.run(cmd, check=True, cwd="/root/seg_dit", stdout=log_f, stderr=subprocess.STDOUT)
    ckpt_vol.commit()
    text = log_path.read_text()
    print(text[-5000:])
    return f"ET stack eval: {log_path}"


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=86_400, volumes=VOLS)
def run_et_stack(
    roi_epochs: int = 40,
    coarse_cache: str = "/checkpoints/coarse_cache",
    cache_split: str = "/checkpoints/splits.json",
    skip_roi_train: bool = False,
    chain_dit_eval: bool = False,
    pixel_ckpt: str = "/checkpoints/pixel_dit_et_best.pth",
):
    """Run Phase 1 calibrate -> Phase 2 ROI train -> Phase 3 eval (streaming logs)."""
    import subprocess, sys
    print("[et-stack] Phase 1/3: TTA + ET threshold calibration...")
    subprocess.run([
        sys.executable, "-u", "scripts/eval_nnunet_full.py",
        "--tta", "--calibrate",
        "--thresholds_out", "/checkpoints/et_thresholds.json",
        "--cache_split", cache_split,
        "--device", "cuda",
        "--num_workers", "8",
    ], check=True, cwd="/root/seg_dit")
    ckpt_vol.commit()

    if not skip_roi_train:
        print("[et-stack] Phase 2/3: ROI ET refiner training...")
        rc = _stream_subprocess([
            sys.executable, "-u", "scripts/train_roi_et.py",
            "--coarse_cache", coarse_cache,
            "--cache_split", cache_split,
            "--epochs", str(roi_epochs),
            "--device", "cuda",
            "--num_workers", "8",
        ], "/checkpoints/roi_et_train.log")
        if rc != 0:
            raise subprocess.CalledProcessError(rc, "train_roi_et")
        ckpt_vol.commit()

    print("[et-stack] Phase 3/3: full pipeline eval...")
    rc = _stream_subprocess([
        sys.executable, "-u", "scripts/eval_et_pipeline.py",
        "--coarse_cache", coarse_cache,
        "--thresholds", "/checkpoints/et_thresholds.json",
        "--roi_ckpt", "/checkpoints/roi_et_best.pth",
        "--cache_split", cache_split,
        "--device", "cuda",
        "--num_workers", "8",
    ], "/checkpoints/et_stack_eval_val.log")
    if rc != 0:
        raise subprocess.CalledProcessError(rc, "eval_et_pipeline")
    ckpt_vol.commit()

    if chain_dit_eval:
        dit_ckpt = _resolve_pixel_ckpt(pixel_ckpt)
        print(f"[et-stack] Phase 4/4: DiT hybrid eval ({dit_ckpt})...")
        rc = _stream_subprocess([
            sys.executable, "-u", "scripts/eval_et_pipeline_dit.py",
            "--pixel_ckpt", dit_ckpt,
            "--coarse_cache", coarse_cache,
            "--thresholds", "/checkpoints/et_thresholds.json",
            "--roi_ckpt", "/checkpoints/roi_et_best.pth",
            "--cache_split", cache_split,
            "--device", "cuda",
            "--num_workers", "8",
        ], "/checkpoints/et_stack_dit_eval_val.log")
        if rc != 0:
            raise subprocess.CalledProcessError(rc, "eval_et_pipeline_dit")
        ckpt_vol.commit()

    return "ET stack complete. See /checkpoints/et_stack_eval_val.log"


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=14_400, volumes=VOLS)
def eval_et_stack_dit(
    pixel_ckpt: str = "/checkpoints/pixel_dit_et_best.pth",
    coarse_cache: str = "/checkpoints/coarse_cache",
    roi_ckpt: str = "/checkpoints/roi_et_best.pth",
    thresholds: str = "/checkpoints/et_thresholds.json",
    eval_split: str = "val",
    cache_split: str = "/checkpoints/splits.json",
    no_roi: bool = False,
):
    """Eval hybrid: TTA + thresholds + Pixel-DiT + optional ROI."""
    import subprocess, sys
    from pathlib import Path
    pixel_ckpt = _resolve_pixel_ckpt(pixel_ckpt)
    log_path = f"/checkpoints/et_stack_dit_eval_{eval_split}.log"
    cmd = [
        sys.executable, "-u", "scripts/eval_et_pipeline_dit.py",
        "--pixel_ckpt", pixel_ckpt,
        "--coarse_cache", coarse_cache,
        "--roi_ckpt", roi_ckpt,
        "--thresholds", thresholds,
        "--eval_split", eval_split,
        "--cache_split", cache_split,
        "--device", "cuda",
        "--num_workers", "8",
    ]
    if no_roi:
        cmd.append("--no_roi")
    rc = _stream_subprocess(cmd, log_path)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, "eval_et_pipeline_dit")
    ckpt_vol.commit()
    return f"ET stack DiT eval: {log_path}"


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=86_400, volumes=VOLS)
def run_et_stack_dit(
    pixel_ckpt: str = "/checkpoints/pixel_dit_et_best.pth",
    roi_epochs: int = 40,
    coarse_cache: str = "/checkpoints/coarse_cache",
    cache_split: str = "/checkpoints/splits.json",
    skip_calibrate: bool = True,
    skip_roi_train: bool = True,
):
    """
    Hybrid stack: shared TTA thresholds + Pixel-DiT + optional ROI.
    Default skips calibrate/ROI train if et_stack already ran (parallel-friendly).
    """
    import subprocess, sys
    from pathlib import Path

    pixel_ckpt = _resolve_pixel_ckpt(pixel_ckpt)
    thr_path = Path("/checkpoints/et_thresholds.json")
    if not skip_calibrate or not thr_path.exists():
        print("[et-stack-dit] Phase 1: TTA + ET threshold calibration...")
        subprocess.run([
            sys.executable, "-u", "scripts/eval_nnunet_full.py",
            "--tta", "--calibrate",
            "--thresholds_out", str(thr_path),
            "--cache_split", cache_split,
            "--device", "cuda",
            "--num_workers", "8",
        ], check=True, cwd="/root/seg_dit")
        ckpt_vol.commit()
    elif thr_path.exists():
        print("[et-stack-dit] Reusing /checkpoints/et_thresholds.json")
    else:
        print("[et-stack-dit] Waiting for et_thresholds.json from parallel et_stack...")
        _wait_for_checkpoint(thr_path, label="et_thresholds.json")

    if not skip_roi_train:
        print("[et-stack-dit] Phase 2: ROI training (shared roi_et_best.pth)...")
        rc = _stream_subprocess([
            sys.executable, "-u", "scripts/train_roi_et.py",
            "--coarse_cache", coarse_cache,
            "--cache_split", cache_split,
            "--epochs", str(roi_epochs),
            "--device", "cuda",
            "--num_workers", "8",
        ], "/checkpoints/roi_et_dit_train.log")
        if rc != 0:
            raise subprocess.CalledProcessError(rc, "train_roi_et")
        ckpt_vol.commit()

    roi_path = Path("/checkpoints/roi_et_best.pth")
    use_roi = roi_path.exists()
    if skip_roi_train and not use_roi:
        print("[et-stack-dit] Waiting for roi_et_best.pth from parallel et_stack...")
        try:
            _wait_for_checkpoint(roi_path, label="roi_et_best.pth")
            use_roi = True
        except TimeoutError:
            print("[et-stack-dit] ROI not ready; eval without gated ROI")

    print("[et-stack-dit] Phase 3: TTA + Pixel-DiT + ROI eval...")
    rc = _stream_subprocess([
        sys.executable, "-u", "scripts/eval_et_pipeline_dit.py",
        "--pixel_ckpt", pixel_ckpt,
        "--coarse_cache", coarse_cache,
        "--thresholds", str(thr_path),
        "--roi_ckpt", str(roi_path),
        "--cache_split", cache_split,
        "--device", "cuda",
        "--num_workers", "8",
        *([] if use_roi else ["--no_roi"]),
    ], "/checkpoints/et_stack_dit_eval_val.log")
    if rc != 0:
        raise subprocess.CalledProcessError(rc, "eval_et_pipeline_dit")
    ckpt_vol.commit()
    return "ET stack DiT complete. See /checkpoints/et_stack_dit_eval_val.log"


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
    val_max_batches: int = -1,
    pred_threshold: float = 0.0,
    low_t_prob: float = 0.75,
    low_t_max: float = 0.2,
    pixel_ckpt: str = "/checkpoints/pixel_dit_et_v2_best.pth",
    refine_mode: str = "et_only",
    et_residual_scale: float = 1.0,
    eval_split: str = "val",
    cache_split: str = "/checkpoints/splits.json",
    coarse_cache: str = "/checkpoints/coarse_cache",
):
    """
    task: unit_tests | extract_tar | extract_zip | extract_zip_parts | inspect_data | inspect_state |
          preprocess | nnunet | nnunet_smoke | precompute | precompute_coarse |
          build_coarse_metadata | verify_coarse | dit_baseline | pixel_dit | pixel_eval |
          pixel_dit_finetune | pixel_refine | pixel_dit_full | pixel_all | all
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

    elif task == "extract_tar":
        print(extract_brats_tar.remote())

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

    elif task == "verify_coarse":
        print(verify_coarse_teacher.remote(
            coarse_cache=coarse_cache,
            cache_split=cache_split,
        ))

    elif task == "pixel_refine":
        print("Step 1/4: Precomputing coarse masks from nnunet_best.pth...")
        print(precompute_coarse.remote(
            cache_split=cache_split,
            cache_dir=coarse_cache,
        ))
        print("Step 2/4: Building coarse-cache metadata...")
        print(build_coarse_metadata.remote(cache_dir=coarse_cache))
        print("Step 3/4: Verifying coarse teacher on full val...")
        print(verify_coarse_teacher.remote(
            coarse_cache=coarse_cache,
            cache_split=cache_split,
        ))
        print("Step 4/4: Training Pixel-DiT...")
        print(train_pixel_dit.remote(
            epochs=epochs or 50,
            batch_size=batch_size or 4,
            cache_split=cache_split,
            coarse_cache=coarse_cache,
        ))

    elif task == "pixel_dit_v2":
        # Streams epoch logs to this terminal (blocks until training finishes).
        # Run: modal run modal_app.py --task pixel_dit_v2 --epochs 50
        print(train_pixel_dit_v2.remote(
            epochs=epochs or 50,
            batch_size=batch_size or 4,
            patch_size=patch_size,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            num_inference_steps=num_inference_steps or 1,
            val_max_batches=val_max_batches,
            mask_threshold=0.5 if pred_threshold == 0.0 else pred_threshold,
            et_residual_scale=et_residual_scale,
            cache_split=cache_split,
            coarse_cache=coarse_cache,
        ))

    elif task == "pixel_dit_v2_bg":
        # Background v2 train (use modal app logs -f to follow).
        _spawn("pixel_dit_v2", train_pixel_dit_v2,
            epochs=epochs or 50,
            batch_size=batch_size or 4,
            patch_size=patch_size,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            num_inference_steps=num_inference_steps or 1,
            val_max_batches=val_max_batches,
            mask_threshold=0.5 if pred_threshold == 0.0 else pred_threshold,
            et_residual_scale=et_residual_scale,
            cache_split=cache_split,
            coarse_cache=coarse_cache,
        )

    elif task == "pixel_tail":
        # Second terminal: streams saved epoch log from checkpoint volume.
        tail_train_log.remote(log_name="pixel_dit_et_v2_train.log")

    elif task == "roi_tail":
        tail_train_log.remote(log_name="roi_et_train.log")

    elif task == "et_calibrate":
        print(calibrate_et_thresholds.remote(cache_split=cache_split))

    elif task == "train_roi_et":
        print(train_roi_et.remote(
            epochs=epochs or 40,
            coarse_cache=coarse_cache,
            cache_split=cache_split,
        ))

    elif task == "et_stack_eval":
        print(eval_et_stack.remote(
            coarse_cache=coarse_cache,
            cache_split=cache_split,
            eval_split=eval_split,
        ))

    elif task == "et_stack":
        # ET>0.90 stack: TTA calibrate -> ROI train -> pipeline eval (terminal logs).
        print(run_et_stack.remote(
            roi_epochs=epochs or 40,
            coarse_cache=coarse_cache,
            cache_split=cache_split,
        ))

    elif task == "et_stack_dit":
        # Hybrid: TTA + thresholds + Pixel-DiT (+ ROI when roi_et_best exists).
        print(run_et_stack_dit.remote(
            pixel_ckpt=_hybrid_pixel_ckpt(pixel_ckpt),
            roi_epochs=epochs or 40,
            coarse_cache=coarse_cache,
            cache_split=cache_split,
            skip_calibrate=True,
            skip_roi_train=True,
        ))

    elif task == "et_stack_dit_eval":
        print(eval_et_stack_dit.remote(
            pixel_ckpt=_hybrid_pixel_ckpt(pixel_ckpt),
            coarse_cache=coarse_cache,
            cache_split=cache_split,
            eval_split=eval_split,
        ))

    elif task == "et_stack_both":
        # Train/eval standard stack (blocking, epoch logs), then chain DiT eval.
        # Avoids spawning 2 A100s at once (DiT wait would hold a GPU idle).
        dit_ckpt = _hybrid_pixel_ckpt(pixel_ckpt)
        print(run_et_stack.remote(
            roi_epochs=epochs or 40,
            coarse_cache=coarse_cache,
            cache_split=cache_split,
            chain_dit_eval=True,
            pixel_ckpt=dit_ckpt,
        ))

    elif task == "pixel_dit":
        # Legacy alias → v2 training (old pixel_dit_et_* checkpoints are preserved).
        print(train_pixel_dit.remote(
            epochs=epochs or 50,
            batch_size=batch_size or 4,
            patch_size=patch_size,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            num_inference_steps=num_inference_steps or 1,
            val_max_batches=val_max_batches,
            mask_threshold=0.5 if pred_threshold == 0.0 else pred_threshold,
            refine_mode=refine_mode,
            et_residual_scale=et_residual_scale,
            ckpt_tag="v2",
            keep_existing_ckpts=True,
            clear_stem_ckpts=False,
            cache_split=cache_split,
            coarse_cache=coarse_cache,
        ))

    elif task == "resume_pixel_dit":
        print(resume_pixel_dit.remote(
            resume_from=pixel_ckpt,
            epochs=epochs or 50,
            batch_size=batch_size or 4,
            cache_split=cache_split,
            coarse_cache=coarse_cache,
        ))

    elif task == "pixel_dit_finetune":
        # 25 epochs after ep-15 ET-only ckpt (16→40). Run with --detach.
        print(finetune_pixel_dit_et.remote(
            resume_from=pixel_ckpt if "epoch" in pixel_ckpt or "et_" in pixel_ckpt
            else "/checkpoints/pixel_dit_et_epoch15.pth",
            epochs=epochs or 40,
            batch_size=batch_size or 4,
            cache_split=cache_split,
            coarse_cache=coarse_cache,
        ))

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
            num_inference_steps=num_inference_steps or 16,
            val_max_batches=val_max_batches,
            pred_threshold=pred_threshold,
            low_t_prob=low_t_prob,
            low_t_max=low_t_max,
            cache_split=cache_split,
            coarse_cache=coarse_cache,
        )

    elif task == "pixel_all":
        print("Step 1/4: Preprocessing slices...")
        print(preprocess_slices.remote(cache_split=cache_split))
        print("Step 2/4: Training nnU-Net-lite (creates nnunet_best.pth)...")
        print(train_nnunet.remote(
            epochs=epochs or 100,
            batch_size=batch_size or 16,
            cache_split=cache_split,
        ))
        print("Step 3/4: Precomputing coarse masks...")
        print(precompute_coarse.remote(
            cache_split=cache_split,
            cache_dir=coarse_cache,
        ))
        print("Step 4/4: Training Pixel-DiT...")
        print(train_pixel_dit.remote(
            epochs=epochs or 50,
            batch_size=batch_size or 4,
            patch_size=patch_size,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            num_inference_steps=num_inference_steps or 8,
            val_max_batches=val_max_batches,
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
            epochs=epochs or 50,
            batch_size=batch_size or 4,
            depth=depth,
            num_heads=num_heads,
            num_inference_steps=num_inference_steps or 8,
            val_max_batches=val_max_batches,
            cache_split=cache_split,
            coarse_cache=coarse_cache,
        ))

    else:
        raise ValueError(
            f"Unknown task: {task}. Options: unit_tests | extract_tar | extract_zip | extract_zip_parts | "
            "inspect_data | inspect_state | preprocess | nnunet | nnunet_smoke | precompute | "
            "precompute_coarse | build_coarse_metadata | dit_baseline | pixel_dit | "
            "pixel_dit_v2 | pixel_dit_v2_bg | pixel_tail | pixel_eval | "
            "et_calibrate | train_roi_et | et_stack_eval | et_stack | "
            "et_stack_dit | et_stack_dit_eval | et_stack_both | roi_tail | "
            "pixel_dit_finetune | pixel_dit_full | pixel_all | all"
        )
