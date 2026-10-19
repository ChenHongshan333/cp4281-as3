"""Grid-phase controls, selection scope and validation figure labels."""

import importlib.util
import math
import unittest

from optional_artifacts.diagnostics import phase_summary, residual_profile, select_rows, render_validation_page, aggregate_profiles


class ScalarTests(unittest.TestCase):
    def test_unequal_counts_are_weighted(self):
        r = phase_summary([62, 32, 64, 96], [31, 32, 32, 32])
        self.assertEqual(r["boundary_mean"], 2)
        self.assertEqual(r["interior_mean"], 2)
        self.assertEqual(r["boundary_excess"], 0)

    def test_zero_denominator_is_null_not_infinity(self):
        self.assertIsNone(phase_summary([1, 0, 0, 0], [1]*4)["boundary_to_interior_ratio"])

    def test_invalid_phase_values_fail(self):
        for sums, counts in (([math.nan]*4, [1]*4), ([-1]*4, [1]*4), ([1]*4, [0]*4)):
            with self.assertRaises(ValueError):
                phase_summary(sums, counts)

    def test_fixed_random_and_rank_ties(self):
        rows = [{"sample_id": i, "psnr": 30., "residual_profile": {"combined": {"boundary_excess": 0.}}} for i in range(1000)]
        selected = select_rows(rows)
        self.assertEqual(selected, select_rows(rows))
        self.assertEqual(len(set(selected["random_01"]+selected["random_02"])), 8)
        self.assertEqual(selected["worst_psnr"], [0, 1, 2, 3])
        self.assertEqual(selected["largest_grid_excess"], [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            select_rows(rows[::-1])

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Existing Pillow required")
    def test_page_geometry_and_non_test_caption(self):
        from PIL import Image
        rows = [{"sample_id": i, "psnr": 30., "ssim": .9, "lpips": .1} for i in range(4)]
        strip = Image.new("RGB", (384, 128), (23, 45, 67))
        page = render_validation_page([strip]*4, rows, "synthetic fixture")
        self.assertEqual(page.size, (1280, 1810))
        self.assertEqual(page.getpixel((50, 154)), (23, 45, 67))


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Existing NumPy required")
class NumericalTests(unittest.TestCase):
    def test_identity_and_constant_bias_are_not_grid_steps(self):
        import numpy as np
        target = np.full((3, 128, 128), .5, np.float32)
        for prediction in (target.copy(), target+.125):
            p = residual_profile(prediction, target)
            self.assertEqual(p["combined"]["boundary_mean"], 0)
            self.assertEqual(p["combined"]["interior_mean"], 0)

    def test_phase_zero_steps_and_phase_shift_control(self):
        import numpy as np
        target = np.full((3, 128, 128), .5, np.float32)
        for shift, expected in ((0, 0), (1, 1)):
            values = .5 + .125*((np.arange(128)-shift)//4 % 2)
            prediction = np.broadcast_to(values, target.shape).astype(np.float32)
            p = residual_profile(prediction, target)
            self.assertEqual(int(np.argmax(p["x"]["phase_means"])), expected)
            self.assertEqual(p["y"]["phase_means"], [0]*4)

    def test_profile_matches_independent_scalar_differences(self):
        import numpy as np
        rng = np.random.default_rng(4281)
        a, b = [rng.random((3, 128, 128), dtype=np.float32) for _ in range(2)]
        p = residual_profile(a, b)
        for name, axis in (("x", 2), ("y", 1)):
            sums, counts = [0.]*4, [0]*4
            for c in range(3):
                for other in range(128):
                    for k in range(1, 128):
                        left = (c, other, k-1) if axis == 2 else (c, k-1, other)
                        right = (c, other, k) if axis == 2 else (c, k, other)
                        value = abs((float(a[right])-float(b[right]))-(float(a[left])-float(b[left])))
                        sums[k % 4] += value
                        counts[k % 4] += 1
            for actual, expected in zip(p[name]["phase_means"], phase_summary(sums, counts)["phase_means"]):
                self.assertAlmostEqual(actual, expected, places=12)
        aggregate = aggregate_profiles([{"residual_profile": p}]*2)
        self.assertAlmostEqual(aggregate["combined"]["boundary_mean"], p["combined"]["boundary_mean"], places=12)

    def test_invalid_shape_dtype_and_range_fail(self):
        import numpy as np
        valid = np.full((3, 128, 128), .5, np.float32)
        for invalid in (valid[:, :-1], valid.astype(np.uint8), valid+1):
            with self.assertRaises(ValueError):
                residual_profile(invalid, valid)


if __name__ == "__main__":
    unittest.main()
