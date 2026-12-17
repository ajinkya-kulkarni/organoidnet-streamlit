import io
import unittest

import numpy as np
import tifffile
from PIL import Image

from analysis import (
    build_summary_row,
    compute_stats,
    draw_classified_outlines,
    export_details,
    load_image,
    mask_filename,
    mask_to_bytes,
    render_instance_mask,
)


class AnalysisTests(unittest.TestCase):
    def test_tiff_bit_depth(self):
        for dtype in (np.uint8, np.uint16):
            buf = io.BytesIO()
            tifffile.imwrite(buf, np.full((256, 256), 100, dtype=dtype))
            if dtype == np.uint8:
                img = load_image(buf)
                self.assertEqual(img.shape, (256, 256, 3))
                self.assertEqual(img.dtype, np.uint8)
                self.assertTrue(np.all(img == 100))
            else:
                with self.assertRaisesRegex(ValueError, "8-bit"):
                    load_image(buf)

    def test_16_bit_png(self):
        buf = io.BytesIO()
        Image.fromarray(np.full((256, 256), 4096, dtype=np.uint16)).save(buf, format="PNG")
        with self.assertRaisesRegex(ValueError, "8-bit"):
            load_image(buf)

    def test_dimensions_and_corrupt_file(self):
        buf = io.BytesIO()
        Image.new("RGB", (255, 256)).save(buf, format="PNG")
        with self.assertRaisesRegex(ValueError, "dimensions"):
            load_image(buf)
        with self.assertRaises(OSError):
            load_image(io.BytesIO(b"invalid image"))

    def test_stats_and_overlay(self):
        mask = np.zeros((8, 8), dtype=np.int32)
        mask[0, 0] = 1
        mask[3:5, 3:6] = 2
        img = np.full((8, 8, 3), 50, dtype=np.uint8)
        img[0, 0] = 49
        df = compute_stats(mask, img, 50)
        self.assertEqual(df["Status"].tolist(), ["Dead", "Live"])
        self.assertEqual(df["area"].tolist(), [1, 6])
        summary = build_summary_row("test", df)
        self.assertEqual(summary["Organoids"], 2)
        overlay = draw_classified_outlines(img, df)
        np.testing.assert_array_equal(overlay[0, 0], [255, 0, 0])
        np.testing.assert_array_equal(overlay[3, 3], [0, 255, 0])
        np.testing.assert_array_equal(overlay[0, -1], [50, 50, 50])

    def test_empty_and_export(self):
        mask = np.zeros((8, 8), dtype=np.int32)
        img = np.zeros((8, 8, 3), dtype=np.uint8)
        df = compute_stats(mask, img)
        self.assertEqual(build_summary_row("blank", df)["Organoids"], 0)
        self.assertEqual(list(export_details("blank", df)), [
            "Image", "label", "area", "mean_intensity", "Status"
        ])
        self.assertFalse(render_instance_mask(mask).any())

    def test_mask_roundtrip_and_colors(self):
        mask = np.array([[0, 1], [70000, 1]], dtype=np.int32)
        result = np.array(Image.open(io.BytesIO(mask_to_bytes(mask))))
        np.testing.assert_array_equal(result, mask)
        colors = render_instance_mask(mask)
        self.assertEqual(colors.dtype, np.uint8)
        np.testing.assert_array_equal(colors, render_instance_mask(mask))
        np.testing.assert_array_equal(colors[0, 0], [0, 0, 0])
        self.assertNotEqual(mask_filename("same.tif", 1), mask_filename("same.tif", 2))
