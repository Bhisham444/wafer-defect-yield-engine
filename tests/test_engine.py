import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model import CLASS_NAMES, WaferCNN, compute_ewma, predict_with_gradcam


class TestWaferEngine(unittest.TestCase):
    def test_model_gradcam_and_rotation(self):
        model = WaferCNN(num_classes=len(CLASS_NAMES))
        state = torch.load(ROOT_DIR / "artifacts" / "best_wafer_cnn.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)

        bundle = np.load(ROOT_DIR / "artifacts" / "wafer_demo_bundle.npz", allow_pickle=True)
        edge_ring_id = int(np.where(bundle["demo_y"] == CLASS_NAMES.index("Edge-Ring"))[0][0])
        wmap = bundle["demo_X"][edge_ring_id]

        probs, pred_idx, cam, latency_ms = predict_with_gradcam(model, wmap, temperature=0.7741)
        self.assertEqual(probs.shape, (9,))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=4)
        self.assertEqual(cam.shape, (64, 64))
        self.assertGreaterEqual(float(cam.min()), 0.0)
        self.assertLessEqual(float(cam.max()), 1.0 + 1e-6)
        self.assertGreater(latency_ms, 0.0)
        self.assertEqual(CLASS_NAMES[pred_idx], "Edge-Ring")

        # 90-degree D4 rotation should preserve Edge-Ring prediction
        probs_rot, pred_rot, _, _ = predict_with_gradcam(model, np.rot90(wmap, k=1).copy(), temperature=0.7741)
        self.assertEqual(CLASS_NAMES[pred_rot], "Edge-Ring")
        self.assertGreater(float(probs_rot[pred_rot]), 0.5)

    def test_ewma_math(self):
        vals = np.array([2.0, 2.0, 3.0, 8.0, 14.0, 22.0])
        ewma = compute_ewma(vals, lam=0.3)
        self.assertAlmostEqual(float(ewma[-1]), 11.5049, places=4)

    def test_metrics_bundle(self):
        metrics = json.loads((ROOT_DIR / "artifacts" / "wafer_metrics.json").read_text(encoding="utf-8"))
        self.assertLess(metrics["ece_after"], metrics["ece_before"])
        self.assertGreater(metrics["test_macro_f1"], 0.80)
        self.assertGreater(metrics["cost_benchmark"]["quant_recall"], metrics["cost_benchmark"]["argmax_recall"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
