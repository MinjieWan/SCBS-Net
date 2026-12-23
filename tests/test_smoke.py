"""Check checkpoint compatibility, inference, and metric arithmetic on CPU."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import compute_metrics, pixel_counts
from inference import load_model, predict_u8
from losses import BackgroundAwareLoss


class SmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def test_public_checkpoints(self):
        frames = torch.rand(1, 1, 5, 32, 32)
        for key in ("tsirmt", "nudt_mirsdt"):
            with self.subTest(checkpoint=key):
                ckpt = ROOT / "checkpoints" / f"scbs_net_{key}.pt"
                model = load_model(ckpt, "cpu", auxiliary=True)
                with torch.inference_mode():
                    logits, aux = model(frames)
                    probability = predict_u8(model, frames)
                    loss = BackgroundAwareLoss()(logits, torch.zeros_like(logits), frames[:, :, -1])
                self.assertEqual(logits.shape, (1, 1, 32, 32))
                self.assertTrue(torch.isfinite(logits).all())
                self.assertEqual([x.shape for x in aux], [logits.shape, logits.shape])
                self.assertTrue(torch.isfinite(loss))
                self.assertEqual(probability.dtype, np.uint8)
                self.assertEqual(probability.shape, (1, 32, 32))

    def test_metrics(self):
        pred = np.array([[True, True], [False, True]])
        label = np.array([[True, False], [True, True]])
        counts = pixel_counts(pred, label)
        self.assertEqual(counts, (2, 1, 1))
        self.assertAlmostEqual(compute_metrics(*counts)["iou"], 0.5)
        self.assertAlmostEqual(compute_metrics(*counts)["f1"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
