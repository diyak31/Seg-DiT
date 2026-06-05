"""
Hybrid ET stack: nnU-Net + TTA + thresholds + Pixel-DiT + optional ROI.

Keeps Pixel-DiT in the loop between TTA coarse and gated ROI refinement.
"""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader

from config import data_cfg, et_stack_cfg
from data.dataset import PixelRefinementDataset, SliceDataset, get_patient_splits
from models.roi_et_refiner import ROIETRefiner
from scripts.eval_et_pipeline import (
    _crop_box,
    load_roi,
    refine_slice_et,
)
from scripts.train_pixel_dit import (
    apply_ckpt_training_args,
    build_model,
    refine_pixel_dit,
    resolve_num_inference_steps,
)
from utils.metrics import compute_all_metrics, metrics_summary
from utils.nnunet_infer import (
    load_nnunet,
    load_thresholds,
    predict_probs,
    prob_to_mask,
    should_refine_roi,
)


EVAL_DIT_VERSION = 4


def parse_args():
    p = argparse.ArgumentParser(description="Eval ET stack with Pixel-DiT")
    p.add_argument("--data_dir", type=str, default="/data")
    p.add_argument("--slice_dir", type=str, default="/checkpoints/slices")
    p.add_argument("--coarse_cache", type=str, default="/checkpoints/coarse_cache")
    p.add_argument("--nnunet_ckpt", type=str, default="/checkpoints/nnunet_best.pth")
    p.add_argument("--pixel_ckpt", type=str, default="/checkpoints/pixel_dit_et_best.pth")
    p.add_argument("--roi_ckpt", type=str, default="/checkpoints/roi_et_best.pth")
    p.add_argument("--thresholds", type=str, default="/checkpoints/et_thresholds.json")
    p.add_argument("--cache_split", type=str, default="/checkpoints/splits.json")
    p.add_argument("--eval_split", type=str, default="val", choices=("val", "test"))
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers", type=int, default=data_cfg.num_workers)
    p.add_argument("--no_tta", action="store_true")
    p.add_argument("--no_roi", action="store_true")
    p.add_argument("--hard_slice_threshold", type=float, default=et_stack_cfg.hard_slice_threshold)
    p.add_argument("--roi_size", type=int, default=et_stack_cfg.roi_size)
    p.add_argument("--roi_margin", type=int, default=et_stack_cfg.roi_margin)
    return p.parse_args()


def load_pixel_dit(ckpt_path: str, device: torch.device):
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Pixel-DiT checkpoint not found: {ckpt_path}")
    args = SimpleNamespace(
        refine_mode="et_only",
        pred_target="x",
        patch_size=4,
        hidden_size=256,
        depth=6,
        num_heads=8,
        mri_channels=4,
        et_residual_scale=1.0,
        flow_path="coarse_to_gt",
        num_inference_steps=1,
        mask_threshold=0.5,
        coarse_t_max=1.0,
        ckpt_tag="",
    )
    apply_ckpt_training_args(args, ckpt_path)
    ckpt = torch.load(ckpt_path, map_location=device)
    ckpt_args = ckpt.get("args", {})
    for key in ("pred_target", "flow_path", "et_residual_scale", "refine_mode"):
        if key in ckpt_args:
            setattr(args, key, ckpt_args[key])

    model = build_model(args).to(device).eval()
    key = "ema_state_dict" if "ema_state_dict" in ckpt else "model_state_dict"
    model.load_state_dict(ckpt[key])
    infer_steps = resolve_num_inference_steps(args.flow_path, args.pred_target, args.num_inference_steps)
    print(
        f"[pipeline-dit] Loaded {ckpt_path} "
        f"(mri_ch={args.mri_channels}, refine_mode={args.refine_mode})"
    )
    return model, args, infer_steps


def mask_to_prob(mask: torch.Tensor) -> torch.Tensor:
    return mask.float().clamp(0.0, 1.0)


def tta_binary_mask(coarse_prob: torch.Tensor, thresholds: tuple[float, float, float]) -> torch.Tensor:
    return prob_to_mask(coarse_prob.unsqueeze(0).cpu(), thresholds)[0]


@torch.no_grad()
def refine_et_channel(
    pixel_model,
    pixel_args,
    infer_steps: int,
    image: torch.Tensor,
    coarse_prob: torch.Tensor,
    device: torch.device,
    thresholds: tuple[float, float, float],
) -> torch.Tensor:
    """Run Pixel-DiT; return refined ET map (H, W) in [0, 1]."""
    mri_ch = int(getattr(pixel_args, "mri_channels", 4))
    if image.dim() == 3:
        img = image[:mri_ch].unsqueeze(0).to(device)
    else:
        img = image[:1, :mri_ch].to(device)
    coarse = coarse_prob.unsqueeze(0).to(device)
    refined = refine_pixel_dit(
        pixel_model,
        img,
        coarse,
        num_steps=infer_steps,
        mask_threshold=pixel_args.mask_threshold,
        flow_path=pixel_args.flow_path,
        pred_target=pixel_args.pred_target,
        refine_mode=pixel_args.refine_mode,
        et_residual_scale=float(pixel_args.et_residual_scale),
        coarse_t_max=pixel_args.coarse_t_max,
        et_infer_threshold=thresholds[2],
    )
    if refined.shape[1] >= 3:
        et = refined[0, 2]
    else:
        et = refined[0, 0]
    return et.detach().cpu().float().clamp(0.0, 1.0)


def build_dit_mask(
    coarse_prob: torch.Tensor,
    et_channel: torch.Tensor,
    thresholds: tuple[float, float, float],
) -> torch.Tensor:
    """WT/TC from TTA coarse; ET from DiT."""
    out = tta_binary_mask(coarse_prob, thresholds).clone()
    out[2] = (et_channel >= thresholds[2]).float()
    return out


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(args.device)
    thresholds = load_thresholds(args.thresholds)
    nnunet = load_nnunet(args.nnunet_ckpt, device)
    pixel_model, pixel_args, infer_steps = load_pixel_dit(args.pixel_ckpt, device)
    roi_model = None if args.no_roi else load_roi(args.roi_ckpt, device)

    splits = get_patient_splits(
        args.data_dir, data_cfg.train_frac, data_cfg.val_frac, data_cfg.split_seed, args.cache_split
    )
    raw = SliceDataset(splits[args.eval_split], args.slice_dir, augment=False)
    cache_ds = PixelRefinementDataset(
        str(Path(args.coarse_cache) / args.eval_split), raw, augment=False
    )
    loader = DataLoader(
        cache_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    use_tta = et_stack_cfg.use_tta and not args.no_tta
    print(f"[pipeline-dit] eval_dit_version={EVAL_DIT_VERSION}")
    print(
        f"[pipeline-dit] split={args.eval_split} slices={len(cache_ds)} "
        f"tta={use_tta} thresholds={thresholds} "
        f"pixel={args.pixel_ckpt} roi={roi_model is not None}"
    )

    tta_metrics, dit_metrics, stack_metrics = [], [], []
    hard_tta, hard_dit, hard_stack = [], [], []
    n_roi = 0

    for batch in loader:
        image = batch["image"]
        mask = batch["mask"]
        coarse_et_dice_batch = batch.get("coarse_et_dice")
        mri4 = image[:, :4].to(device, non_blocking=True)

        prob = predict_probs(nnunet, mri4, tta=use_tta).cpu()

        for b in range(prob.shape[0]):
            gt = mask[b]
            coarse_prob = prob[b]
            cd = None
            if coarse_et_dice_batch is not None:
                cd = float(
                    coarse_et_dice_batch[b].item()
                    if torch.is_tensor(coarse_et_dice_batch[b])
                    else coarse_et_dice_batch[b]
                )

            tta_bin = tta_binary_mask(coarse_prob, thresholds)
            tta_m = compute_all_metrics(tta_bin.numpy(), gt.numpy())
            tta_metrics.append(tta_m)

            et_ch = refine_et_channel(
                pixel_model, pixel_args, infer_steps, image[b], coarse_prob, device, thresholds
            )
            dit_prob = build_dit_mask(coarse_prob, et_ch, thresholds)
            dit_m = compute_all_metrics(dit_prob.numpy(), gt.numpy())
            dit_metrics.append(dit_m)

            stack_prob = dit_prob.clone()
            if roi_model is not None and should_refine_roi(
                coarse_prob[2:3], args.hard_slice_threshold, coarse_et_dice=cd
            ):
                stack_prob = refine_slice_et(
                    roi_model, image[b], dit_prob, device, args.roi_size, args.roi_margin
                )
                stack_prob[0:2] = tta_bin[0:2]
                n_roi += 1

            stack_m = compute_all_metrics(stack_prob.numpy(), gt.numpy())
            stack_metrics.append(stack_m)

            if cd is not None and cd < args.hard_slice_threshold:
                hard_tta.append(tta_m)
                hard_dit.append(dit_m)
                hard_stack.append(stack_m)

    def avg(ms):
        if not ms:
            return {}
        keys = ms[0].keys()
        return {k: sum(m[k] for m in ms) / len(ms) for k in keys}

    tta_avg = avg(tta_metrics)
    dit_avg = avg(dit_metrics)
    stack_avg = avg(stack_metrics)
    dit_delta = {k: dit_avg[k] - tta_avg[k] for k in dit_avg}
    stack_delta = {k: stack_avg[k] - tta_avg[k] for k in stack_avg}

    print(f"\nTTA+thr (coarse) | {metrics_summary(tta_avg)}")
    print(f"+ Pixel-DiT      | {metrics_summary(dit_avg)}  (Δ ET {dit_delta['Dice_ET']:+.4f})")
    print(f"+ ROI (full stack) | {metrics_summary(stack_avg)}  (Δ ET {stack_delta['Dice_ET']:+.4f})")
    print(f"ROI refined slices={n_roi}/{len(tta_metrics)}")

    if hard_tta:
        ht, hd, hs = avg(hard_tta), avg(hard_dit), avg(hard_stack)
        print(
            f"Hard (n={len(hard_tta)}) | TTA ET={ht['Dice_ET']:.4f} "
            f"DIT ET={hd['Dice_ET']:.4f} stack ET={hs['Dice_ET']:.4f} "
            f"Δ(stack)={hs['Dice_ET'] - ht['Dice_ET']:+.4f}"
        )

    if stack_avg.get("Dice_ET", 0) >= 0.90:
        print("\n*** ET Dice >= 0.90 target met (DiT hybrid) ***")
    else:
        print(f"\nET Dice gap to 0.90: {0.90 - stack_avg.get('Dice_ET', 0):.4f}")


if __name__ == "__main__":
    main()
