# Seg-DiT: Baseline Implementation

## Project Structure
```
seg_dit/
├── data/
│   ├── dataset.py          # BraTS 2021 dataset + preprocessing
│   └── transforms.py       # Augmentation pipeline
├── models/
│   ├── nnunet_lite.py      # nnU-Net-lite coarse segmenter
│   └── standard_dit.py     # Standard DiT baseline (latent-space)
├── losses/
│   └── seg_losses.py       # Dice, boundary, DDPM losses
├── utils/
│   ├── metrics.py          # Dice, HD95, Surface Dice
│   └── viz.py              # W&B visualization helpers
├── scripts/
│   ├── train_nnunet.py     # Train nnU-Net-lite
│   └── train_dit_baseline.py  # Train Standard DiT baseline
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

### On Modal (A100)
```bash
modal run modal_app.py --task nnunet
modal run modal_app.py --task dit_baseline
```

## Evaluation Metrics
- **Dice**: Segmentation overlap per subregion (WT, TC, ET)
- **HD95**: 95th percentile Hausdorff distance (boundary accuracy)
- **Surface Dice**: Boundary overlap at 1mm tolerance
