"""E3 sampling/ranking, display range and native-pixel montage geometry."""

import importlib.util
import unittest

from evaluation.qualitative import RANDOM_IDS, PAGE_SIZE, PANEL_X, PANEL_Y, select_examples, render_page

HAS_PIL = importlib.util.find_spec("PIL") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def fixture(n=1000):
    return [{"sample_id": i, "light_count": i % 4 + 1, "psnr": float(i), "ssim": 0.9, "lpips": 0.1}
            for i in range(n)]


class QualitativeSelectionTests(unittest.TestCase):
    def test_common_seed_is_fixed_independent_of_model_scores(self):
        rows = fixture()
        first = select_examples(rows)
        for row in rows:
            row["psnr"] = 1000-row["psnr"]
        second = select_examples(rows)
        self.assertEqual(first["random_ids"], RANDOM_IDS)
        self.assertEqual(second["random_ids"], RANDOM_IDS)

    def test_worst_is_lowest_psnr_with_lowest_sample_id_tie(self):
        rows = fixture(12)
        for row in rows:
            row["psnr"] = 100.0
        rows[9]["psnr"], rows[7]["psnr"], rows[2]["psnr"], rows[3]["psnr"] = 1, 2, 2, 3
        self.assertEqual(select_examples(rows)["worst_ids"], [9, 2, 7, 3])

    def test_random_worst_overlap_is_retained_without_resampling(self):
        selected = select_examples(fixture(8))
        self.assertEqual(len(set(selected["random_ids"])), 8)
        self.assertEqual(selected["overlap_ids"], [0, 1, 2, 3])

    def test_missing_or_duplicate_source_rows_are_rejected(self):
        for value in (1, -1):
            rows = fixture(12)
            rows[0]["sample_id"] = value
            with self.assertRaises(ValueError):
                select_examples(rows)

    def test_nonfinite_scores_are_rejected(self):
        for key in ("psnr", "ssim", "lpips"):
            rows = fixture(12)
            rows[1][key] = float("nan")
            with self.assertRaises(ValueError):
                select_examples(rows)

    def test_short_or_invalid_light_count_records_are_rejected(self):
        with self.assertRaises(ValueError):
            select_examples(fixture(7))
        rows = fixture(12)
        rows[0]["light_count"] = 0
        with self.assertRaises(ValueError):
            select_examples(rows)


@unittest.skipUnless(HAS_PIL, "Requires existing Pillow")
class QualitativePageTests(unittest.TestCase):
    def test_panels_preserve_order_orientation_and_integer_nearest_zoom(self):
        from PIL import Image
        strip = Image.new("RGB", (384, 128))
        for column, color in enumerate(((255, 0, 0), (0, 255, 0), (0, 0, 255))):
            strip.paste(color, (column*128, 0, (column+1)*128, 128))
            strip.putpixel((column*128, 0), (255, 255, 0))
        page = render_page([strip]*4, fixture(4), "SYNTHETIC LAYOUT TEST", "Not experimental results")
        self.assertEqual(page.size, PAGE_SIZE)
        for y in PANEL_Y:
            for x, color in zip(PANEL_X, ((255, 0, 0), (0, 255, 0), (0, 0, 255))):
                self.assertEqual(page.getpixel((x, y)), (255, 255, 0))
                self.assertEqual(page.getpixel((x+2, y+2)), (255, 255, 0))
                self.assertEqual(page.getpixel((x+3, y)), color)
                self.assertEqual(page.getpixel((x+100, y+383)), color)

    def test_non_native_or_incomplete_montage_is_rejected(self):
        from PIL import Image
        with self.assertRaises(ValueError):
            render_page([Image.new("RGB", (128, 128))]*4, fixture(4), "title", "subtitle")
        with self.assertRaises(ValueError):
            render_page([Image.new("RGB", (384, 128))]*3, fixture(3), "title", "subtitle")


@unittest.skipUnless(HAS_NUMPY, "Requires existing NumPy")
class QualitativePixelsTests(unittest.TestCase):
    def test_identical_image_has_exact_original_truth_and_black_error(self):
        import numpy as np
        from evaluation.qualitative import native_triptych
        target = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)*20
        prediction = (target.astype(np.float32)/np.float32(255)).transpose(2, 0, 1)
        strip = native_triptych(target, prediction)
        np.testing.assert_array_equal(strip[:, :2], target)
        np.testing.assert_array_equal(strip[:, 2:4], target)
        np.testing.assert_array_equal(strip[:, 4:], 0)

    def test_error_gain_before_display_rounding_and_fixed_saturation(self):
        import numpy as np
        from evaluation.qualitative import native_triptych
        target = np.zeros((2, 2, 3), dtype=np.uint8)
        prediction = np.zeros((3, 2, 2), dtype=np.float32)
        prediction[:, 0, 0] = [0.125, 0.25, 0.5]
        strip = native_triptych(target, prediction)
        np.testing.assert_array_equal(strip[0, 2], [32, 64, 128])
        np.testing.assert_array_equal(strip[0, 4], [128, 255, 255])
        np.testing.assert_array_equal(strip[1], 0)

    def test_nonfinite_wrong_dtype_shape_or_range_is_rejected(self):
        import numpy as np
        from evaluation.qualitative import native_triptych
        target = np.zeros((2, 2, 3), dtype=np.uint8)
        prediction = np.zeros((3, 2, 2), dtype=np.float32)
        for bad in (prediction.astype(np.float64), prediction+float("nan"), prediction+1.1, prediction[:1]):
            with self.assertRaises(ValueError):
                native_triptych(target, bad)


if __name__ == "__main__":
    unittest.main()
