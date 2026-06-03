"""
Smoke tests for the Pixel-DiT MVP.

Run from 231n/seg_dit:
    python -m unittest test_pixel_dit_mvp.py
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch

from data.dataset import PixelRefinementDataset, SliceDataset
from losses.seg_losses import FlowMatchingSegLoss
from models.nnunet_lite import NNUNetLite
from models.pixel_dit import PixelDiT
from scripts.train_pixel_dit import refine_pixel_dit, sample_flow_inputs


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

        refined = refine_pixel_dit(model, image, coarse, num_steps=2, seed=7)
        self.assertEqual(tuple(refined.shape), (1, 3, 192, 192))
        self.assertTrue(torch.all((refined == 0) | (refined == 1)))

    def test_flow_loss_backward(self):
        model = PixelDiT(hidden_size=32, depth=1, num_heads=4)
        image = torch.randn(1, 4, 192, 192)
        coarse = torch.rand(1, 3, 192, 192)
        mask = (torch.rand(1, 3, 192, 192) > 0.7).float()
        x_t, velocity_target, t = sample_flow_inputs(mask)
        velocity_pred = model(x_t, image, coarse, t)
        pred_clean_state = x_t + (1.0 - t.view(1, 1, 1, 1)) * velocity_pred

        loss_fn = FlowMatchingSegLoss(
            flow_mse_weight=1.0,
            bce_weight=0.0,
            dice_weight=0.0,
            boundary_weight=0.0,
        )
        loss, loss_dict = loss_fn(velocity_pred, velocity_target, pred_clean_state, mask)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(loss_dict["loss_bce"], 0.0)
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))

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
            self.assertEqual(tuple(item["image"].shape), (4, 192, 192))
            self.assertEqual(tuple(item["coarse_prob"].shape), (3, 192, 192))
            self.assertTrue(item["has_et"])


if __name__ == "__main__":
    unittest.main()
