# Seg-DiT: Baseline Implementation

## Project Structure
```
seg_dit/
├── data/
│   ├── dataset.py          # BraTS 2021 dataset + preprocessing
│   └── transforms.py       # Augmentation pipeline
├── models/
│   ├── nnunet_lite.py      # nnU-Net-lite coarse segmenter
│   ├── standard_dit.py     # Standard DiT baseline (latent-space)
│   └── pixel_dit.py        # Pixel-space flow-matching refiner
├── losses/
│   └── seg_losses.py       # Dice, boundary, DDPM losses
├── utils/
│   ├── metrics.py          # Dice, HD95, Surface Dice
│   └── viz.py              # W&B visualization helpers
├── scripts/
│   ├── train_nnunet.py     # Train nnU-Net-lite
│   ├── precompute_coarse_masks.py  # Cache coarse masks for Pixel-DiT
│   ├── train_dit_baseline.py  # Train Standard DiT baseline
│   └── train_pixel_dit.py  # Train Pixel-DiT MVP
├── modal_app.py            # Modal deployment (A100)
└── config.py               # All hyperparameters
```

## Setup
```bash
pip install torch torchvision monai diffusers transformers \
            nibabel wandb modal scipy scikit-image einops timm
```

## Data
Download BraTS 2021 from https://www.synapse.org/#!Synapse:syn27046444
Expected structure:
```
/data/brats2021/
└── TrainingData/
    ├── BraTS2021_00000/
    │   ├── BraTS2021_00000_t1.nii.gz
    │   ├── BraTS2021_00000_t1ce.nii.gz
    │   ├── BraTS2021_00000_t2.nii.gz
    │   ├── BraTS2021_00000_flair.nii.gz
    │   └── BraTS2021_00000_seg.nii.gz
    └── ...
```

## Training

### Step 1: Train nnU-Net-lite (coarse segmenter)
```bash
python scripts/train_nnunet.py --data_dir /data/brats2021 --epochs 200
```

### Step 2: Train Standard DiT baseline
```bash
python scripts/train_dit_baseline.py --data_dir /data/brats2021 \
    --nnunet_ckpt checkpoints/nnunet_best.pth --epochs 100
```

### Step 3: Train Pixel-DiT (coarse-anchored refiner)
Requires a fresh coarse cache from the current `nnunet_best.pth` (writes `coarse_cache/nnunet_source.json`).

```bash
# 1) Rebuild coarse cache from nnU-Net best ckpt (overwrites in place)
python scripts/precompute_coarse_masks.py \
    --data_dir /data/brats2021 \
    --slice_dir checkpoints/slices \
    --nnunet_ckpt checkpoints/nnunet_best.pth \
    --cache_dir checkpoints/coarse_cache \
    --overwrite

# 2) Verify cached coarse val Dice_ET ~0.90 before training DiT
python scripts/train_pixel_dit.py \
    --coarse_cache checkpoints/coarse_cache \
    --nnunet_ckpt checkpoints/nnunet_best.pth \
    --verify_coarse_only \
    --min_coarse_et_dice 0.88

# 3) Train ET-only Pixel-DiT (JiT x-pred; WT/TC locked to nnU-Net)
python scripts/train_pixel_dit.py \
    --data_dir /data/brats2021 \
    --slice_dir checkpoints/slices \
    --coarse_cache checkpoints/coarse_cache \
    --nnunet_ckpt checkpoints/nnunet_best.pth \
    --ckpt_dir checkpoints \
    --refine_mode et_only \
    --flow_path coarse_to_gt \
    --pred_target x \
    --epochs 50
```

Modal (full pipeline: precompute → verify → train):

```bash
modal run modal_app.py --task pixel_refine --epochs 50
```

Long Pixel-DiT train (keep job alive after your terminal closes):

```bash
modal run --detach modal_app.py --task pixel_dit --epochs 50
modal app logs <APP_ID>   # from detach output
```

ET finetune from epoch-15 checkpoint (25 more epochs, looser ET scales):

```bash
modal run --detach modal_app.py --task pixel_dit_finetune
# optional: --pixel-ckpt /checkpoints/pixel_dit_epoch15.pth --epochs 40
```

Legacy generative path (noise → GT, not recommended):
```bash
python scripts/train_pixel_dit.py ... --flow_path noise_to_gt --anchor_weight 0
```

## Pixel-DiT refinement plan

Pipeline: **MRI → nnU-Net-lite → coarse mask → Pixel-DiT → final WT/TC/ET**.

### Why the first MVP underperformed
| Issue | Effect |
|--------|--------|
| Training path noise → GT | Model never learns “edit coarse,” only “generate mask” |
| Inference from pure noise | Throws away nnU-Net bulk shape at test time |
| Checkpoint picked on HD95 only | Best ckpt had low Dice (0.733 ET) |

### Code changes (default `refine_mode et_only`, `--pred_target x`)
1. **ET-only head** — 1-channel DiT refines ET; **WT/TC hard-copied** from nnU-Net at inference
2. **Coarse-anchored bridge** — train on `x_t = (1-t)*coarse_ET + t*GT_ET`; JiT **x-pred** at `t=0`
3. **1-step inference** — `--num_inference_steps 1`, `--et_residual_scale 1.0`
4. **Losses** — Dice/BCE/boundary on ET only + optional `coarse_preserve` on ET channel
5. **Checkpoint** — `pixel_dit_et_best.pth` when val ET Dice beats coarse (WT drop guard still applies)

Legacy 3-channel refiner: `--refine_mode all`. Legacy velocity: `--pred_target v`.

### Step-by-step experiment plan
| Step | Action | Success criterion |
|------|--------|-------------------|
| 0 | Confirm `nnunet_best.pth` uses decoder skip fix | Coarse ET Dice ≥ ~0.80 on val |
| 1 | Rebuild coarse cache if nnU-Net retrained | Cache counts match splits |
| 2 | Train Pixel-DiT: `--flow_path coarse_to_gt --epochs 50` | Val `ΔDice_ET ≥ 0` vs coarse |
| 3 | Run full val eval: `--eval_only --eval_split val` | Log `pixel_dit_eval_val.log` committed |
| 4 | If Dice OK but HD95 flat: raise `--boundary_weight`, keep anchor | `ΔHD95_ET ≤ 0` vs coarse |
| 5 | If still drifts: add boundary-band-only anchor (future) | SurfDice_ET ↑ |
| 6 | Test-set eval once val beats coarse on Dice + HD95 | Report WT/TC/ET table |

### Baseline numbers (prior 25-epoch noise-path run)
| Model | ET Dice | ET HD95 | ET SurfDice |
|---|---:|---:|---:|
| nnU-Net coarse baseline | 0.809 | 20.3 mm | 0.789 |
| Pixel-DiT (legacy noise path) | 0.733–0.780 | ~20.1 mm | 0.708–0.754 |

Re-run training with `coarse_to_gt` and update this table after the next Modal job.

### On Modal (A100)
```bash
modal run modal_app.py --task nnunet
modal run modal_app.py --task dit_baseline
modal run modal_app.py --task pixel_all
```

## Evaluation Metrics
- **Dice**: Segmentation overlap per subregion (WT, TC, ET)
- **HD95**: 95th percentile Hausdorff distance (boundary accuracy)
- **Surface Dice**: Boundary overlap at 1mm tolerance
