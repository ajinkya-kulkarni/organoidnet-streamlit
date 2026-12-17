import unittest

import numpy as np
from skimage.measure import regionprops

from patch_inference import _instance_priority, predict_large_image


class PatchInferenceTests(unittest.TestCase):
    def test_tile_centroid_priority(self):
        mask = np.zeros((256, 256), dtype=np.int32)
        mask[10:20, 10:20] = 1
        mask[123:133, 123:133] = 2
        corner, center = regionprops(mask)
        self.assertGreater(_instance_priority(center, 256), _instance_priority(corner, 256))

    def test_overlap_stitching(self):
        image = np.zeros((256, 448, 3), dtype=np.uint8)
        image[100:120, 210:230] = 1
        image[180:195, 50:65] = 1
        from skimage.measure import label

        result = predict_large_image(lambda p: label(p[..., 0] > 0), image)
        self.assertEqual(len(np.unique(result[result > 0])), 2)
        np.testing.assert_array_equal(result > 0, image[..., 0] > 0)

    def test_blank_and_small_instance_filter(self):
        img = np.zeros((256, 256, 3), dtype=np.uint8)
        self.assertFalse(predict_large_image(lambda p: p[..., 0], img).any())
        mask = np.zeros((256, 256), dtype=np.int32)
        mask[5:7, 5:10] = 1
        mask[30:33, 30:34] = 2
        result = predict_large_image(lambda p: mask.copy(), img)
        self.assertEqual(np.count_nonzero(result), 12)
