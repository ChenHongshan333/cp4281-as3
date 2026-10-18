"""Selection safety, closed-form metric fixtures and an independent Gaussian SSIM."""

import copy
import importlib.util
import math
import unittest

from evaluation.protocol import validate_completion, validate_ema_metadata

HAS_NUMERIC = all(importlib.util.find_spec(name) is not None for name in ("numpy", "skimage"))
HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_NUMERIC:
    import numpy as np
    from evaluation.metrics import mean_scores, per_image_psnr, per_image_ssim, per_image_lpips
if HAS_NUMERIC and HAS_TORCH:
    import torch


def completion_fixture():
    expected = {"job_id": "123", "best_step": 40000, "best_validation_psnr_db": 20.0}
    result = {"purpose": "formal", "job_id": "123", "step": 40000,
              "formal_training_complete": True, "stop_reason": "requested_step",
              "dataset_splits": ["train", "validation"], "test_ood_read": False,
              "best": {"step": 40000, "score": 20.0, "filename": "best_step_00040000.pt", "sha256": "a" * 64},
              "validation_history": [{"step": step, "mean_image_psnr": step / 2000,
                                      "images": 1000, "weights": "EMA", "purpose": "formal"}
                                     for step in range(2000, 40001, 2000)]}
    return result, expected


class SelectionTests(unittest.TestCase):
    def test_completed_run_selects_reported_best(self):
        result, expected = completion_fixture()
        self.assertEqual(validate_completion(result, expected), result["best"])

    def test_incomplete_or_missing_validation_is_rejected(self):
        for key, value in (("step", 39999), ("formal_training_complete", False),
                           ("stop_reason", "signal"), ("validation_history", [])):
            result, expected = completion_fixture()
            result[key] = value
            with self.assertRaises(ValueError):
                validate_completion(result, expected)

    def test_checkpoint_path_or_unverified_hash_is_rejected(self):
        for key, value in (("filename", "../best_step_00040000.pt"), ("sha256", ""), ("step", 22000)):
            result, expected = completion_fixture()
            result["best"][key] = value
            with self.assertRaises(ValueError):
                validate_completion(result, expected)

    def test_pointer_to_nonmaximum_is_rejected(self):
        result, expected = completion_fixture()
        result["validation_history"][0]["mean_image_psnr"] = 21.0
        with self.assertRaises(ValueError):
            validate_completion(result, expected)

    def test_validation_tie_selects_earliest_step(self):
        result, expected = completion_fixture()
        result["validation_history"][10]["mean_image_psnr"] = 20.0
        with self.assertRaises(ValueError):
            validate_completion(result, expected)
        result["best"].update(step=22000, filename="best_step_00022000.pt")
        expected["best_step"] = 22000
        self.assertEqual(validate_completion(result, expected)["step"], 22000)

    def test_prior_test_access_is_rejected(self):
        result, expected = completion_fixture()
        result["test_ood_read"] = True
        with self.assertRaises(ValueError):
            validate_completion(result, expected)

    def test_online_or_incompatible_checkpoint_is_rejected(self):
        result, expected = completion_fixture()
        selected = validate_completion(result, expected)
        state = {"schema": 1, "weights": "EMA", "step": 40000, "validation_psnr": 20.0,
                 "config": {"image_size": 128}, "provenance": {"source": "abc"}, "model": {"weight": [1]}}
        validate_ema_metadata(state, state["config"], state["provenance"], selected)
        for key, value in (("weights", "online"), ("step", 22000), ("provenance", {}), ("optimizer", {})):
            changed = copy.deepcopy(state)
            changed[key] = value
            with self.assertRaises(ValueError):
                validate_ema_metadata(changed, state["config"], state["provenance"], selected)


@unittest.skipUnless(HAS_NUMERIC, "Requires existing NumPy and scikit-image")
class NumericMetricTests(unittest.TestCase):
    def test_joint_rgb_psnr_matches_closed_form(self):
        target = np.zeros((1, 3, 16, 16), dtype=np.float32)
        prediction = target.copy()
        prediction[:] = np.asarray([0.125, 0.25, 0.5])[:, None, None]
        expected = -10 * math.log10((0.125**2 + 0.25**2 + 0.5**2) / 3)
        self.assertAlmostEqual(per_image_psnr(prediction, target)[0], expected, places=12)

    def test_mean_image_psnr_is_not_pooled_mse_psnr(self):
        target = np.zeros((2, 3, 16, 16), dtype=np.float32)
        prediction = np.stack([np.full((3, 16, 16), v, dtype=np.float32) for v in (0.125, 0.5)])
        score = mean_scores(per_image_psnr(prediction, target))
        expected = (-20 * math.log10(0.125) - 20 * math.log10(0.5)) / 2
        self.assertAlmostEqual(score, expected, places=12)
        self.assertGreater(abs(score + 10 * math.log10((0.125**2 + 0.5**2) / 2)), 1)

    def test_psnr_identity_has_recorded_finite_cap(self):
        image = np.zeros((1, 3, 16, 16), dtype=np.float32)
        self.assertEqual(per_image_psnr(image, image).tolist(), [120.0])

    def test_ssim_identity_and_rgb_constant_luminance_formula(self):
        a = np.full((1, 3, 16, 16), 0.25, dtype=np.float64)
        b = np.full_like(a, 0.5)
        expected = (2 * 0.25 * 0.5 + 0.01**2) / (0.25**2 + 0.5**2 + 0.01**2)
        self.assertAlmostEqual(per_image_ssim(a, b)[0], expected, places=10)
        self.assertAlmostEqual(per_image_ssim(a, a)[0], 1, places=12)

    def test_ssim_matches_independent_11_by_11_gaussian_windows(self):
        rng = np.random.default_rng(4281)
        a, b = rng.uniform(0.1, 0.9, (2, 3, 16, 16))
        weights = np.exp(-np.arange(-5, 6, dtype=np.float64)**2 / (2 * 1.5**2))
        weights /= weights.sum()
        kernel = np.outer(weights, weights)
        channel_scores = []
        for x, y in zip(a, b):
            x = np.lib.stride_tricks.sliding_window_view(x, (11, 11))
            y = np.lib.stride_tricks.sliding_window_view(y, (11, 11))
            average = lambda value: np.einsum("...ij,ij->...", value, kernel)
            ux, uy = average(x), average(y)
            vx, vy = average(x*x) - ux*ux, average(y*y) - uy*uy
            covariance = average(x*y) - ux*uy
            ssim = ((2*ux*uy + 0.01**2) * (2*covariance + 0.03**2)
                    / ((ux*ux + uy*uy + 0.01**2) * (vx + vy + 0.03**2)))
            channel_scores.append(ssim.mean())
        np.testing.assert_allclose(per_image_ssim(a[None], b[None]), [np.mean(channel_scores)], atol=1e-10, rtol=0)

    def test_invalid_shape_dtype_range_or_nonfinite_input_is_rejected(self):
        valid = np.zeros((1, 3, 16, 16), dtype=np.float32)
        for bad in (valid.astype(np.uint8), valid[:, :1], valid + 1.1, valid + np.nan):
            with self.assertRaises(ValueError):
                per_image_psnr(bad, valid)
        with self.assertRaises(ValueError):
            mean_scores([])
        with self.assertRaises(ValueError):
            per_image_ssim(valid[:, :, :10], valid[:, :, :10])


@unittest.skipUnless(HAS_NUMERIC and HAS_TORCH, "Requires existing numerical/torch environment")
class LPIPSMetricTests(unittest.TestCase):
    def fixture(self):
        class Probe(torch.nn.Module):
            def forward(self, prediction, target):
                self.seen = (prediction.detach().clone(), target.detach().clone())
                return (prediction-target).square().mean((1, 2, 3), keepdim=True)
        return Probe().eval().requires_grad_(False)

    def test_range_mapping_and_raw_per_image_distance_without_loss_weight(self):
        metric = self.fixture()
        prediction = torch.stack([torch.zeros(3, 32, 32), torch.full((3, 32, 32), 0.25)])
        target = torch.stack([torch.ones(3, 32, 32), torch.full((3, 32, 32), 0.75)])
        np.testing.assert_array_equal(per_image_lpips(metric, prediction, target), [4.0, 1.0])
        self.assertEqual(metric.seen[0][0].min().item(), -1)
        self.assertEqual(metric.seen[1][0].max().item(), 1)

    def test_unfrozen_training_mode_or_wrong_dtype_is_rejected(self):
        image = torch.zeros(1, 3, 32, 32)
        with self.assertRaises(ValueError):
            per_image_lpips(self.fixture().train(), image, image)
        unfrozen = self.fixture()
        unfrozen.register_parameter("weight", torch.nn.Parameter(torch.ones(())))
        with self.assertRaises(ValueError):
            per_image_lpips(unfrozen, image, image)
        with self.assertRaises(ValueError):
            per_image_lpips(self.fixture(), image.double(), image.double())


if __name__ == "__main__":
    unittest.main()
