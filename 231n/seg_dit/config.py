"""
config.py — Central hyperparameter config for Seg-DiT baselines.
Edit here; everything else imports from this file.
"""

from dataclasses import dataclass, field
from typing import Tuple


# ──────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────
@dataclass
class DataConfig:
    data_dir: str = "/data"
    # BraTS label map: 0=bg, 1=NCR/NET, 2=ED, 4=ET
    # Subregions: WT=1+2+4, TC=1+4, ET=4
    label_values: Tuple[int, ...] = (0, 1, 2, 4)
    n_classes: int = 3          # WT, TC, ET channels
    modalities: Tuple[str, ...] = ("t1", "t1ce", "t2", "flair")
    n_modalities: int = 4
    volume_shape: Tuple[int, ...] = (240, 240, 155)
    # 2D training: slice along axial axis (axis=2)
    slice_axis: int = 2
    roi_size: Tuple[int, int] = (192, 192)  # center-crop per slice
    # Only slices with any tumor content (saves ~40% empty slices)
    skip_empty_slices: bool = True
    empty_threshold: float = 0.05  # fraction of fg pixels
    # Patient-level split (reproducible with seed)
    train_frac: float = 0.80
    val_frac: float = 0.10
    test_frac: float = 0.10
    split_seed: int = 42
    num_workers: int = 4


# ──────────────────────────────────────────────
# nnU-Net-lite
# ──────────────────────────────────────────────
@dataclass
class NNUNetConfig:
    in_channels: int = 4          # T1, T1ce, T2, FLAIR
    out_channels: int = 3         # WT, TC, ET
    # Encoder feature map sizes per level
    features: Tuple[int, ...] = (32, 64, 128, 256, 320)
    dropout: float = 0.1
    # Training
    batch_size: int = 8
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 1e-5
    lr_scheduler: str = "cosine"  # "cosine" | "poly"
    warmup_epochs: int = 10
    # Loss weights
    dice_weight: float = 0.5
    ce_weight: float = 0.5
    # Augmentation
    aug_prob: float = 0.5
    flip_axes: Tuple[int, ...] = (0, 1)
    # Checkpointing
    ckpt_dir: str = "checkpoints"
    save_every: int = 5


# ──────────────────────────────────────────────
# Standard DiT Baseline (latent-space)
# ──────────────────────────────────────────────
@dataclass
class StandardDiTConfig:
    # VAE (from diffusers / Stability AI)
    vae_model_id: str = "stabilityai/sd-vae-ft-mse"
    vae_scale_factor: int = 8      # VAE downsample factor
    latent_channels: int = 4       # VAE latent dim
    # DiT architecture (lightweight)
    input_size: int = 24           # spatial size of latent (192 / 8)
    patch_size: int = 2
    hidden_size: int = 512
    depth: int = 8                 # number of DiT blocks
    num_heads: int = 8
    mlp_ratio: float = 4.0
    # Conditioning: coarse mask channels passed as extra latent tokens
    cond_channels: int = 3         # coarse WT/TC/ET in pixel space
    # Diffusion (DDPM)
    num_train_timesteps: int = 1000
    beta_schedule: str = "squaredcos_cap_v2"
    prediction_type: str = "epsilon"
    # Training
    batch_size: int = 4
    epochs: int = 100
    lr: float = 1e-4
    weight_decay: float = 1e-4
    lr_scheduler: str = "cosine"
    warmup_steps: int = 500
    grad_clip: float = 1.0
    ema_decay: float = 0.9999
    # Inference
    num_inference_steps: int = 50
    # Input to DiT encoder: 4 MRI modalities projected into latent
    mri_in_channels: int = 4
    # Checkpointing
    ckpt_dir: str = "checkpoints"
    save_every: int = 5
    # W&B
    wandb_project: str = "seg-dit-baselines"
    wandb_entity: str = ""         # set your entity


# ──────────────────────────────────────────────
# Modal / Compute
# ──────────────────────────────────────────────
@dataclass
class ModalConfig:
    gpu: str = "A100"
    cpu: int = 8
    memory: int = 64_000           # MB
    timeout: int = 86_400          # 24h
    image_name: str = "seg-dit-env"
    data_volume: str = "brats2021"


# ──────────────────────────────────────────────
# Convenience: instantiate all at once
# ──────────────────────────────────────────────
data_cfg = DataConfig()
nnunet_cfg = NNUNetConfig()
dit_cfg = StandardDiTConfig()
modal_cfg = ModalConfig()