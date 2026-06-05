"""
config.py — Central hyperparameter config for Seg-DiT baselines.
Edit here; everything else imports from this file.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple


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
# Pixel-DiT refiner (coarse → refined mask)
# ──────────────────────────────────────────────
@dataclass
class PixelDiTConfig:
    # coarse_to_gt: flow from nnU-Net coarse state to GT (recommended)
    # noise_to_gt:    legacy generative path from pure noise
    flow_path: str = "coarse_to_gt"
    # et_only: JiT refiner on ET channel only; WT/TC hard-copied from nnU-Net
    # all: legacy 3-channel refiner
    refine_mode: str = "et_only"
    # x: JiT-style direct clean-mask prediction (recommended for refinement)
    # v: legacy flow velocity prediction
    pred_target: str = "x"
    et_residual_scale: float = 1.0
    batch_size: int = 4
    epochs: int = 50
    lr: float = 5e-5
    patch_size: int = 4
    hidden_size: int = 256
    depth: int = 6
    num_heads: int = 8
    # 1-step x-pred from coarse at t=0 (multi-step hurt WT in val)
    num_inference_steps: int = 1
    mask_threshold: float = 0.5
    flow_weight: float = 0.05
    flow_t_max: float = 0.5
    x_mse_weight: float = 0.25
    bce_weight: float = 0.75
    dice_weight: float = 1.0
    boundary_weight: float = 0.25
    anchor_weight: float = 0.35
    coarse_preserve_weight: float = 0.5
    # Per-channel residual: WT, TC, ET (limit bulk drift; allow ET edits)
    residual_scales: str = "0.35,0.6,1.0"
    anchor_interior_weight: float = 0.25
    anchor_boundary_weight: float = 5.0
    # 1.0 = train/infer full coarse→GT bridge; 0.35 only allows ~35% correction (too weak)
    coarse_t_max: float = 1.0
    min_refine_dice_et: float = 0.001
    # Uniform override for all channels (None = use residual_scales)
    residual_scale: Optional[float] = None
    max_wt_dice_drop: float = 0.015
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    # -1 = full val set each eval epoch (matches verify_coarse); >0 limits batches
    val_max_batches: int = -1
    coarse_dropout_prob: float = 0.05
    coarse_morph_prob: float = 0.20
    et_weight: float = 5.0
    et_channel_weight: float = 3.0
    hard_slice_power: float = 2.0
    hard_slice_min_weight: float = 0.05
    hard_slice_eval_threshold: float = 0.70
    # Train near t=0 to match 1-step JiT inference (transformative ET edits)
    t_train_max: float = 0.05
    low_t_prob: float = 1.0
    low_t_max: float = 0.05
    boundary_band_weight: float = 0.50
    mri_channels: int = 6
    ckpt_tag: str = "v2"
    et_infer_threshold: Optional[float] = None
    nnunet_ckpt: str = "/checkpoints/nnunet_best.pth"
    # Full-val coarse ET Dice floor before Pixel-DiT training (cached nnU-Net teacher)
    min_coarse_et_dice: float = 0.88
    coarse_verify_max_batches: Optional[int] = None
    wandb_project: str = "seg-dit-pixel"


# ──────────────────────────────────────────────
# ET>0.90 stack (TTA + threshold + ROI refiner)
# ──────────────────────────────────────────────
@dataclass
class ETStackConfig:
    use_tta: bool = True
    et_calibrate_min: float = 0.35
    et_calibrate_max: float = 0.65
    et_calibrate_step: float = 0.02
    thresholds_path: str = "/checkpoints/et_thresholds.json"
    roi_size: int = 96
    roi_margin: int = 12
    roi_epochs: int = 40
    roi_batch_size: int = 16
    roi_lr: float = 1e-3
    hard_slice_threshold: float = 0.75
    roi_ckpt: str = "/checkpoints/roi_et_best.pth"
    pixel_ckpt: str = "/checkpoints/pixel_dit_et_best.pth"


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
pixel_dit_cfg = PixelDiTConfig()
et_stack_cfg = ETStackConfig()
modal_cfg = ModalConfig()