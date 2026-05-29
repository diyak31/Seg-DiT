"""
modal_app.py — Run baseline training on Modal A100.

Usage:
    modal run modal_app.py --task nnunet          # Step 1: train coarse segmenter
    modal run modal_app.py --task precompute      # Step 2: cache VAE latents (~25 min)
    modal run modal_app.py --task dit_baseline    # Step 3: train DiT (uses cache)
    modal run modal_app.py --task all             # Full pipeline, sequential

Setup:
    modal token new
    modal volume create brats2021                 # BraTS data already uploaded here
    modal secret create wandb WANDB_API_KEY=<key>
"""

import modal
from pathlib import Path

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
SECS  = [modal.Secret.from_name("wandb")]


# ─────────────────────────────────────────────────────────────

@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=86_400, volumes=VOLS, secrets=SECS)
def train_nnunet(epochs: int = 100, batch_size: int = 8):
    """Step 1 — Train nnU-Net-lite coarse segmenter (~3-5h)."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "scripts/train_nnunet.py",
        "--data_dir",    "/data",
        "--epochs",      str(epochs),
        "--batch_size",  str(batch_size),
        "--ckpt_dir",    "/checkpoints",
        "--device",      "cuda",
        "--num_workers", "8",
    ], check=True, cwd="/root/seg_dit")
    ckpt_vol.commit()
    return "nnU-Net-lite training complete"


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=7_200, volumes=VOLS, secrets=SECS)
def precompute_latents(batch_size: int = 32):
    """Step 2 — Cache VAE latents + coarse masks to disk (~20-30 min)."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "scripts/precompute_latents.py",
        "--data_dir",    "/data",
        "--nnunet_ckpt", "/checkpoints/nnunet_best.pth",
        "--cache_dir",   "/checkpoints/latent_cache",
        "--batch_size",  str(batch_size),
        "--device",      "cuda",
        "--num_workers", "8",
    ], check=True, cwd="/root/seg_dit")
    ckpt_vol.commit()
    return "Latent precompute complete"


@app.function(gpu=GPU, cpu=8, memory=48_000, timeout=86_400, volumes=VOLS, secrets=SECS)
def train_dit_baseline(epochs: int = 100, batch_size: int = 4):
    """Step 3 — Train Standard DiT baseline using cached latents (~3-4h)."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "scripts/train_dit_baseline.py",
        "--data_dir",     "/data",
        "--nnunet_ckpt",  "/checkpoints/nnunet_best.pth",
        "--latent_cache", "/checkpoints/latent_cache",
        "--epochs",       str(epochs),
        "--batch_size",   str(batch_size),
        "--ckpt_dir",     "/checkpoints",
        "--device",       "cuda",
        "--num_workers",  "8",
    ], check=True, cwd="/root/seg_dit")
    ckpt_vol.commit()
    return "Standard DiT training complete"


# ─────────────────────────────────────────────────────────────

@app.local_entrypoint()
def main(task: str = "nnunet"):
    """
    task: nnunet | precompute | dit_baseline | all
    Recommended: modal run --detach modal_app.py --task all
    """
    if task == "nnunet":
        print(train_nnunet.remote())

    elif task == "precompute":
        print(precompute_latents.remote())

    elif task == "dit_baseline":
        print(train_dit_baseline.remote())

    elif task == "all":
        print("Step 1/3: Training nnU-Net-lite...")
        print(train_nnunet.remote())
        print("Step 2/3: Precomputing VAE latents...")
        print(precompute_latents.remote())
        print("Step 3/3: Training Standard DiT baseline...")
        print(train_dit_baseline.remote())

    else:
        raise ValueError(f"Unknown task: {task}. Options: nnunet | precompute | dit_baseline | all")