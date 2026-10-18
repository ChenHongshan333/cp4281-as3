"""Check planning units, checkpoint counts and selection of genuinely safe trials."""

import unittest
from training.config import TrainConfig
from training.profile_plan import choose_candidate, estimate_run, has_headroom


class ProfilePlanTests(unittest.TestCase):
    def test_time_units_and_default_validation_checkpoint_counts(self):
        result = estimate_run(TrainConfig(), 1.0, 10.0, 64, 2.0)
        self.assertEqual(result["validation_passes"], 20)
        self.assertEqual(result["checkpoint_writes"], 40)
        self.assertEqual(result["estimated_seconds"], 40000 + 3125 + 80)
        self.assertEqual(result["suggested_partition"], "gpu-long")

    def test_nondivisible_final_step_is_counted_once(self):
        result = estimate_run(TrainConfig(total_steps=11, warmup_steps=2, validation_every=4, save_every=3),
                              1, 1, 1000, 1)
        self.assertEqual(result["validation_passes"], 3)  # 4,8,11
        self.assertEqual(result["checkpoint_writes"], 6)  # 3,4,6,8,9,11

    def test_allocated_and_reserved_memory_headroom(self):
        self.assertTrue(has_headroom(80, 90, 100))
        self.assertFalse(has_headroom(86, 90, 100))
        self.assertFalse(has_headroom(80, 96, 100))
        self.assertFalse(has_headroom(80, 79, 100))

    def test_fast_oom_or_low_headroom_is_not_recommended(self):
        trials = [{"status": "OOM", "mean_update_seconds": 0.1},
                  {"status": "FIT", "headroom_safe": False, "mean_update_seconds": 0.2},
                  {"status": "FIT", "headroom_safe": True, "mean_update_seconds": 0.5}]
        self.assertIs(choose_candidate(trials), trials[2])
        with self.assertRaises(ValueError):
            choose_candidate(trials[:2])

    def test_invalid_measurements_rejected(self):
        for value in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                estimate_run(TrainConfig(), value, 1, 64, 1)


if __name__ == "__main__":
    unittest.main()
