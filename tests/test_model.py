import unittest

import numpy as np

from model import load_model, predict


class ModelTests(unittest.TestCase):
    def test_checkpoint_and_patch_inference(self):
        model = load_model()
        self.assertFalse(model.training)
        self.assertEqual(next(model.parameters()).device.type, "cpu")
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
        mask = predict(model, image)
        self.assertEqual(mask.shape, (256, 256))
        self.assertTrue(np.isfinite(mask).all())
        self.assertTrue((mask >= 0).all())
