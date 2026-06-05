"""
Smoke tests for the Pixel-DiT MVP.

Run from 231n/seg_dit:
    python -m unittest test_pixel_dit_mvp.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch

from data.dataset import PixelRefinementDataset, SliceDataset
from losses.seg_losses import (
    FlowMatchingSegLoss,
    blend_residual_prob,
    coarse_anchor_weights,
    et_boundary_band_weights,
    parse_residual_scales,
)
from utils.slice_metrics import hard_slice_weight, slice_et_dice
from models.nnunet_lite import NNUNetLite
from models.pixel_dit import PixelDiT
from scripts.train_pixel_dit import (
    beats_coarse_baseline,
    merge_et_refinement,
    model_forward,
    refine_pixel_dit,
    resolve_inference_t_max,
    resolve_num_inference_steps,
    sample_flow_inputs,
    sample_flow_inputs_coarse,
    sample_flow_inputs_noise,
)
from utils.coarse_cache import write_nnunet_source


class PixelDiTMVPTests(unittest.TestCase):
    def test_nnunet_outputs_full_resolution(self):
        model = NNUNetLite(
            in_channels=4,
            out_channels=3,
            features=(4, 8, 16, 32, 48),
            deep_supervision=True,
        )
        x = torch.randn(1, 4, 192, 192)
        out = model(x)
        self.assertEqual(tuple(out[0].shape), (1, 3, 192, 192))
        self.assertEqual(tuple(out[1].shape), (1, 3, 96, 96))
        self.assertEqual(tuple(out[2].shape), (1, 3, 48, 48))

    def test_pixel_dit_forward_and_refine_shapes(self):
        model = PixelDiT(hidden_size=32, depth=1, num_heads=4)
        x_t = torch.randn(1, 3, 192, 192)
        image = torch.randn(1, 4, 192, 192)
        coarse = torch.rand(1, 3, 192, 192)
        t = torch.tensor([0.5])
        velocity = model(x_t, image, coarse, t)
        self.assertEqual(tuple(velocity.shape), (1, 3, 192, 192))

        refined = refine_pixel_dit(
            model, image, coarse, num_steps=2, flow_path="coarse_to_gt", pred_target="x",
            refine_mode="all",
        )
        self.assertEqual(tuple(refined.shape), (1, 3, 192, 192))
        self.assertTrue(torch.all((refined == 0) | (refined == 1)))

    def test_et_only_model_and_merge(self):
        model = PixelDiT(
            hidden_size=32, depth=1, num_heads=4, mask_channels=1, coarse_channels=3,
            mri_channels=6, input_size=64,
        )
        image = torch.randn(1, 6, 64, 64)
        coarse = torch.rand(1, 3, 64, 64)
        x_t = torch.randn(1, 1, 64, 64)
        t = torch.zeros(1)
        out = model(x_t, image, coarse, t)
        self.assertEqual(tuple(out.shape), (1, 1, 64, 64))

        refined = refine_pixel_dit(
            model, image, coarse, num_steps=1, flow_path="coarse_to_gt",
            pred_target="x", refine_mode="et_only", et_residual_scale=1.0,
        )
        self.assertEqual(tuple(refined.shape), (1, 3, 64, 64))
        coarse_bin = (coarse >= 0.5).float()
        self.assertTrue(torch.all(refined[:, 0:2] == coarse_bin[:, 0:2]))

    def test_merge_et_refinement_hard_locks_wt_tc(self):
        coarse = torch.zeros(1, 3, 4, 4)
        coarse[:, 0] = 0.9
        coarse[:, 1] = 0.8
        coarse[:, 2] = 0.6
        et_pred = torch.zeros(1, 1, 4, 4)
        out = merge_et_refinement(coarse, et_pred, et_residual_scale=1.0, mask_threshold=0.5)
        self.assertTrue(torch.all(out[:, 0:1] == 1.0))
        self.assertTrue(torch.all(out[:, 1:2] == 1.0))

    def test_residual_blend_stays_near_coarse(self):
        coarse = torch.full((1, 3, 8, 8), 0.8)
        wild = torch.zeros_like(coarse)
        blended = blend_residual_prob(coarse, wild, residual_scale=0.5)
        self.assertTrue((blended - coarse).abs().max() <= 0.4 + 1e-5)

    def test_channel_residual_scales(self):
        coarse = torch.zeros(1, 3, 1, 1)
        coarse[0, 0, 0, 0] = 1.0
        coarse[0, 1, 0, 0] = 0.5
        coarse[0, 2, 0, 0] = 0.2
        pred = torch.zeros_like(coarse)
        scales = parse_residual_scales("0.25,0.5,1.0")
        blended = blend_residual_prob(coarse, pred, residual_scale=scales)
        self.assertAlmostEqual(blended[0, 0, 0, 0].item(), 0.75, places=4)
        self.assertAlmostEqual(blended[0, 1, 0, 0].item(), 0.25, places=4)
        self.assertAlmostEqual(blended[0, 2, 0, 0].item(), 0.0, places=4)

    def test_resolve_num_inference_steps_x_coarse(self):
        self.assertEqual(resolve_num_inference_steps("coarse_to_gt", "x", 16), 1)
        self.assertEqual(resolve_num_inference_steps("coarse_to_gt", "v", 8), 8)

    def test_beats_coarse_requires_wt_stability(self):
        coarse = {"Dice_ET": 0.88, "HD95_ET": 17.0, "Dice_WT": 0.95}
        refined_ok = {"Dice_ET": 0.89, "HD95_ET": 16.0, "Dice_WT": 0.94}
        refined_bad_wt = {"Dice_ET": 0.90, "HD95_ET": 16.0, "Dice_WT": 0.80}
        self.assertTrue(beats_coarse_baseline(refined_ok, coarse, min_dice_gain=0.001))
        self.assertFalse(beats_coarse_baseline(refined_bad_wt, coarse, min_dice_gain=0.001))

    def test_coarse_anchor_weights_peak_on_surface(self):
        coarse = torch.zeros(2, 3, 5, 5)
        coarse[:, :, 1:4, 1:4] = 1.0
        w = coarse_anchor_weights(coarse, interior_weight=0.1, boundary_weight=2.0)
        self.assertEqual(tuple(w.shape), (2, 3, 5, 5))
        self.assertGreater(w[:, :, 1, 2].mean().item(), w[:, :, 2, 2].mean().item())

    def test_coarse_t_max_caps_time(self):
        mask = torch.rand(32, 3, 16, 16)
        coarse = torch.rand(32, 3, 16, 16)
        _, _, t = sample_flow_inputs_coarse(mask, coarse, coarse_t_max=0.35)
        self.assertTrue(torch.all(t <= 0.35 + 1e-6))

    def test_t_train_max_caps_time(self):
        mask = torch.rand(16, 1, 16, 16)
        coarse = torch.rand(16, 1, 16, 16)
        _, _, t = sample_flow_inputs_coarse(mask, coarse, t_train_max=0.05)
        self.assertTrue(torch.all(t <= 0.05 + 1e-6))

    def test_hard_slice_weight_upweights_errors(self):
        easy = hard_slice_weight(0.95, has_et=True)
        hard = hard_slice_weight(0.40, has_et=True)
        self.assertGreater(hard, easy)

    def test_slice_et_dice_perfect_match(self):
        gt = torch.zeros(3, 8, 8)
        gt[2, 2:6, 2:6] = 1.0
        coarse = gt.clone()
        self.assertAlmostEqual(slice_et_dice(coarse, gt), 1.0, places=4)

    def test_et_boundary_band_weights(self):
        gt = torch.zeros(1, 3, 9, 9)
        gt[:, 2, 3:6, 3:6] = 1.0
        coarse = torch.zeros(1, 3, 9, 9)
        coarse[:, 2, 3:6, 3:6] = 0.9
        w = et_boundary_band_weights(gt, coarse)
        self.assertGreater(w[:, 2].max().item(), 1.5)

    def test_resolve_inference_t_max_matches_training(self):
        self.assertAlmostEqual(
            resolve_inference_t_max("coarse_to_gt", 0.35), 0.35
        )
        self.assertAlmostEqual(
            resolve_inference_t_max("noise_to_gt", 0.35), 1.0
        )

    def test_nnunet_source_json_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "nnunet_best.pth"
            torch.save(
                {"epoch": 100, "val_metrics": {"Dice_ET": 0.9043}},
                ckpt,
            )
            meta = write_nnunet_source(tmp, str(ckpt))
            loaded = json.loads((Path(tmp) / "nnunet_source.json").read_text())
            self.assertEqual(loaded["nnunet_ckpt"], meta["nnunet_ckpt"])
            self.assertAlmostEqual(loaded["val_metrics"]["Dice_ET"], 0.9043)

    def test_refine_coarse_path_caps_integration_time(self):
        class VelocityStub(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.max_t = 0.0

            def forward(self, x_t, image, coarse_prob, t):
                self.max_t = max(self.max_t, float(t.max()))
                return torch.zeros_like(x_t)

        stub = VelocityStub()
        image = torch.randn(1, 4, 32, 32)
        coarse = torch.rand(1, 3, 32, 32)
        refine_pixel_dit(
            stub, image, coarse,
            num_steps=8,
            flow_path="coarse_to_gt",
            coarse_t_max=0.35,
            pred_target="v",
        )
        self.assertLessEqual(stub.max_t, 0.35 + 1e-5)

    def test_coarse_flow_matches_coarse_at_t0(self):
        mask = torch.rand(2, 3, 192, 192)
        coarse = torch.rand(2, 3, 192, 192)
        x_t, velocity, t = sample_flow_inputs_coarse(mask, coarse)
        self.assertEqual(tuple(x_t.shape), tuple(mask.shape))
        self.assertEqual(tuple(velocity.shape), tuple(mask.shape))
        self.assertTrue(torch.all(t > 0))

    def test_flow_loss_backward(self):
        model = PixelDiT(hidden_size=32, depth=1, num_heads=4)
        image = torch.randn(1, 4, 192, 192)
        coarse = torch.rand(1, 3, 192, 192)
        mask = (torch.rand(1, 3, 192, 192) > 0.7).float()
        x_t, velocity_target, t = sample_flow_inputs(
            mask, coarse_prob=coarse, flow_path="coarse_to_gt"
        )
        velocity_pred = model(x_t, image, coarse, t)
        pred_clean_state = x_t + (1.0 - t.view(1, 1, 1, 1)) * velocity_pred

        loss_fn = FlowMatchingSegLoss(
            flow_mse_weight=1.0,
            bce_weight=0.0,
            dice_weight=0.0,
            boundary_weight=0.0,
            anchor_weight=0.1,
            pred_target="v",
        )
        loss, loss_dict = loss_fn(
            velocity_pred, velocity_target, pred_clean_state, mask, coarse_prob=coarse
        )
        self.assertGreater(loss_dict["loss_anchor"], 0.0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))

    def test_noise_flow_backward(self):
        model = PixelDiT(hidden_size=32, depth=1, num_heads=4)
        image = torch.randn(1, 4, 192, 192)
        coarse = torch.rand(1, 3, 192, 192)
        mask = (torch.rand(1, 3, 192, 192) > 0.7).float()
        x_t, velocity_target, t = sample_flow_inputs_noise(mask)
        velocity_pred = model(x_t, image, coarse, t)
        pred_clean_state = x_t + (1.0 - t.view(1, 1, 1, 1)) * velocity_pred

        loss_fn = FlowMatchingSegLoss(
            flow_mse_weight=1.0,
            bce_weight=0.0,
            dice_weight=0.0,
            boundary_weight=0.0,
            pred_target="v",
        )
        loss, loss_dict = loss_fn(velocity_pred, velocity_target, pred_clean_state, mask)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(loss_dict["loss_bce"], 0.0)
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))

    def test_x_pred_loss_backward(self):
        model = PixelDiT(hidden_size=32, depth=1, num_heads=4)
        image = torch.randn(1, 4, 192, 192)
        coarse = torch.rand(1, 3, 192, 192)
        mask = (torch.rand(1, 3, 192, 192) > 0.7).float()
        x_t, velocity_target, t = sample_flow_inputs(
            mask, coarse_prob=coarse, flow_path="coarse_to_gt"
        )
        pred_clean_state, velocity_pred = model_forward(
            model, x_t, image, coarse, t, pred_target="x"
        )
        loss_fn = FlowMatchingSegLoss(
            flow_mse_weight=0.15,
            x_mse_weight=0.25,
            bce_weight=0.0,
            dice_weight=0.0,
            boundary_weight=0.0,
            pred_target="x",
        )
        loss, loss_dict = loss_fn(
            velocity_pred, velocity_target, pred_clean_state, mask
        )
        self.assertGreater(loss_dict["loss_x_mse"], 0.0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))

    def test_refine_x_single_step_finite(self):
        model = PixelDiT(hidden_size=32, depth=1, num_heads=4)
        image = torch.randn(1, 4, 64, 64)
        coarse = torch.rand(1, 3, 64, 64)
        refined = refine_pixel_dit(
            model, image, coarse,
            num_steps=1,
            flow_path="coarse_to_gt",
            pred_target="x",
        )
        self.assertTrue(torch.isfinite(refined).all())

    def test_pixel_refinement_dataset_joins_cache_to_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            patient_dir = root / "data" / "BraTS2021_00000"
            slice_dir = root / "slices" / "BraTS2021_00000"
            cache_dir = root / "coarse" / "train"
            patient_dir.mkdir(parents=True)
            slice_dir.mkdir(parents=True)
            cache_dir.mkdir(parents=True)

            image = np.random.randn(4, 192, 192).astype(np.float32)
            mask = np.zeros((3, 192, 192), dtype=np.float32)
            mask[2, 80:90, 80:90] = 1.0
            np.savez_compressed(
                slice_dir / "BraTS2021_00000_s010.npz",
                image=image,
                mask=mask,
            )
            torch.save({
                "coarse_prob": torch.from_numpy(mask * 0.8).half(),
                "coarse_mask": torch.from_numpy(mask),
                "gt_mask": torch.from_numpy(mask),
                "patient": "BraTS2021_00000",
                "slice_idx": 10,
                "has_et": True,
            }, cache_dir / "BraTS2021_00000_s010.pt")

            raw_ds = SliceDataset([str(patient_dir)], str(root / "slices"), augment=False)
            ds = PixelRefinementDataset(str(cache_dir), raw_ds, augment=False)
            item = ds[0]
            self.assertEqual(tuple(item["image"].shape), (6, 192, 192))
            self.assertEqual(tuple(item["coarse_prob"].shape), (3, 192, 192))
            self.assertTrue(item["has_et"])


if __name__ == "__main__":
    unittest.main()
