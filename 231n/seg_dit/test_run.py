"""
Smoke test: runs preprocess on all data then trains for 2 epochs.
Verifies the full pipeline works end to end.
"""
import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.3.1", "torchvision==0.18.1",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "nibabel", "diffusers>=0.27.0", "transformers>=4.40.0",
        "accelerate", "wandb", "scipy", "scikit-image",
        "einops", "timm", "huggingface_hub",
    )
    .add_local_dir(".", remote_path="/root/seg_dit")
)

app      = modal.App("seg-dit-test", image=image)
data_vol = modal.Volume.from_name("brats2021")
ckpt_vol = modal.Volume.from_name("seg-dit-checkpoints")

@app.function(
    cpu=16, memory=48_000, timeout=3600,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
)
def preprocess():
    """Preprocess all slices — run once, takes ~25 min."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "scripts/preprocess_slices.py",
        "--data_dir",    "/data",
        "--out_dir",     "/checkpoints/slices",
        "--num_workers", "16",
    ], check=True, cwd="/root/seg_dit")
    ckpt_vol.commit()
    return "Preprocessing done"


@app.function(
    gpu="A100-40GB",
    cpu=8, memory=48_000, timeout=1800,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
    secrets=[modal.Secret.from_name("wandb")],
)
def train_2epochs():
    """Train 2 epochs using preprocessed slices — should finish in ~5 min."""
    import subprocess, sys
    subprocess.run([
        sys.executable, "scripts/train_nnunet.py",
        "--data_dir",    "/data",
        "--slice_dir",   "/checkpoints/slices",
        "--epochs",      "2",
        "--batch_size",  "16",
        "--ckpt_dir",    "/checkpoints",
        "--device",      "cuda",
        "--num_workers", "8",
        "--no_wandb",
    ], check=True, cwd="/root/seg_dit")
    return "2-epoch training done"


@app.local_entrypoint()
def main(task: str = "both"):
    """task: preprocess | train | both"""
    if task == "preprocess":
        print(preprocess.remote())
    elif task == "train":
        print(train_2epochs.remote())
    elif task == "both":
        print(preprocess.remote())
        print(train_2epochs.remote())