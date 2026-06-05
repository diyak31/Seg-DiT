"""Smoke tests for ET>0.90 stack."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch

from models.roi_et_refiner import ROIETRefiner
from utils.nnunet_infer import prob_to_mask, should_refine_roi


class ETStackTests(unittest.TestCase):
    def test_tta_prob_shape(self):
        from models.nnunet_lite import NNUNetLite
        from utils.nnunet_infer import predict_probs

        model = NNUNetLite(
            in_channels=4, out_channels=3, features=(4, 8, 16, 32, 48), deep_supervision=False,
        ).eval()
        x = torch.randn(2, 4, 64, 64)
        p = predict_probs(model, x, tta=True)
        self.assertEqual(tuple(p.shape), (2, 3, 64, 64))

    def test_per_channel_threshold(self):
        prob = torch.tensor([[[[0.6]], [[0.4]], [[0.45]]]])
        m = prob_to_mask(prob, (0.5, 0.5, 0.4))
        self.assertEqual(float(m[0, 2, 0, 0]), 1.0)

    def test_should_refine_hard_slice(self):
        self.assertTrue(should_refine_roi(torch.rand(1, 1, 32, 32), coarse_et_dice=0.5))
        self.assertFalse(should_refine_roi(torch.rand(1, 1, 32, 32), coarse_et_dice=0.95))

    def test_roi_refiner_forward(self):
        model = ROIETRefiner()
        x = torch.randn(2, 4, 96, 96)
        y = model(x)
        self.assertEqual(tuple(y.shape), (2, 1, 96, 96))
        self.assertTrue((y >= 0).all() and (y <= 1).all())

    def test_roi_blend_clamped(self):
        coarse = torch.rand(1, 1, 32, 32)
        pred = torch.rand(1, 1, 32, 32)
        blended = ROIETRefiner.blend_roi(coarse, pred, residual_scale=0.5)
        self.assertEqual(tuple(blended.shape), tuple(coarse.shape))
        self.assertTrue((blended >= 0).all() and (blended <= 1).all())

    def test_et_bbox_fixed_roi_size(self):
        from utils.nnunet_infer import et_bbox

        roi_size = 96
        H, W = 192, 192
        coarse = torch.zeros(H, W)
        coarse[40:150, 30:140] = 1.0  # wide ET blob -> would exceed roi_size without center crop
        y0, x0, y1, x1 = et_bbox(coarse, None, margin=12, roi_size=roi_size, H=H, W=W)
        self.assertEqual(y1 - y0, roi_size)
        self.assertEqual(x1 - x0, roi_size)

if __name__ == "__main__":
    unittest.main()
