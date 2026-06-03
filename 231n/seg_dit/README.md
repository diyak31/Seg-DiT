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

### Step 3: Train Pixel-DiT MVP
Retrain nnU-Net-lite after the full-resolution decoder fix before using this path.
```bash
python scripts/precompute_coarse_masks.py \
    --data_dir /data/brats2021 \
    --slice_dir checkpoints/slices \
    --nnunet_ckpt checkpoints/nnunet_best.pth \
    --cache_dir checkpoints/coarse_cache

python scripts/train_pixel_dit.py \
    --data_dir /data/brats2021 \
    --slice_dir checkpoints/slices \
    --coarse_cache checkpoints/coarse_cache \
    --ckpt_dir checkpoints
```

Flow-only ablation:
```bash
python scripts/train_pixel_dit.py \
    --data_dir /data/brats2021 \
    --slice_dir checkpoints/slices \
    --coarse_cache checkpoints/coarse_cache \
    --bce_weight 0 --dice_weight 0 --boundary_weight 0
```

## Pixel-DiT Handoff Notes

Pixel-DiT is wired up and trains end-to-end on Modal, but it is not yet better
than the nnU-Net coarse baseline overall.

Latest completed run:
- Modal app: `ap-BlXCQ0vAswCdZjQwPI6AOb`
- Dataset: direct `/data` patients with `/checkpoints/splits.json`
- Split sizes: `1000/125/126` patients
- Coarse cache: `22551/2513/3203` train/val/test slices
- Training: 25 epochs, aligned direct-dataset run
- Checkpoints persisted: `pixel_dit_best.pth`, `pixel_dit_last.pth`

| Model | ET Dice | ET HD95 | ET SurfDice |
|---|---:|---:|---:|
| nnU-Net coarse baseline | 0.809 | 20.3 mm | 0.789 |
| Pixel-DiT best HD95 checkpoint | 0.733 | 20.08 mm | 0.708 |
| Pixel-DiT epoch 25 | 0.780 | 20.1 mm | 0.754 |

Read: Pixel-DiT learns and gives a small ET HD95 improvement, but it gives up
too much Dice and Surface Dice. The next experiment should make the refiner more
copy-preserving, likely by starting from the coarse mask and learning residual
boundary edits instead of regenerating the mask from noise.

The full-validation eval job did not leave a committed eval log, so the table
above is from sampled validation during the completed 25-epoch run.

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
