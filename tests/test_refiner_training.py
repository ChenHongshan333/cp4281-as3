"""Recovery, target layout and optional-scope controls; existing cluster torch."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import numpy as np
    import torch
    from optional_artifacts.refiner_training import (RefinerConfig, RefinerLoss, PredictionSplit,
        SyntheticSplit, make_trainer, advance_probe, compare_recovery_states)
    from training.core import seed_everything


@unittest.skipUnless(HAS_TORCH, "Use existing cluster vipe; no local installation")
class RefinerTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def config(self):
        return RefinerConfig(image_size=64, total_steps=4, warmup_steps=1,
                             batch_size=2, micro_batch=1, validation_every=2,
                             save_every=1, log_every=1, precision="fp32")

    def trainer(self, provenance=None):
        # Unit-test stand-in only; the CUDA recovery check uses actual LPIPS.
        class PerceptualStub(torch.nn.Module):
            def forward(self, a, b):
                return (a-b).square().mean((1, 2, 3), keepdim=True)
        config = self.config()
        return make_trainer(config, SyntheticSplit(7, 64, 1), SyntheticSplit(4, 64, 2),
                            RefinerLoss(PerceptualStub(), config), "cpu",
                            {"synthetic": True} if provenance is None else provenance, width=2)

    def test_resume_matches_continuous_across_shuffle_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp)/"continuous", Path(temp)/"interrupted"
            seed_everything(428104)
            continuous = self.trainer()
            advance_probe(continuous, a, 4)
            seed_everything(428104)
            interrupted = self.trainer()
            advance_probe(interrupted, b, 2)
            resumed = self.trainer()
            resumed.resume(b)
            advance_probe(resumed, b, 4)
            compare_recovery_states(continuous, resumed, a, b)
            self.assertEqual(resumed.stream.epoch, 1)

    def test_resume_rejects_different_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            trainer = self.trainer()
            advance_probe(trainer, temp, 2)
            other = self.trainer({"synthetic": True, "different_cache": True})
            with self.assertRaisesRegex(ValueError, "differs"):
                other.resume(temp)

    def test_resume_rejects_corrupt_selected_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            trainer = self.trainer()
            advance_probe(trainer, temp, 2)
            (Path(temp)/trainer.best["filename"]).write_bytes(b"corrupt synthetic test file")
            with self.assertRaisesRegex(ValueError, "missing or corrupt"):
                self.trainer().resume(temp)

    def test_target_rgb_orientation_order_precision_and_source_immutability(self):
        data = PredictionSplit.__new__(PredictionSplit)
        data.predictions = np.linspace(0, 1, 2*3*128*128, dtype=np.float32).reshape(2, 3, 128, 128)
        data.images = (np.arange(2*128*128*3) % 256).astype(np.uint8).reshape(2, 128, 128, 3)
        before = data.images.copy(), data.predictions.copy()
        base, target = data.batch([1, 0], "cpu", 128)
        self.assertTrue(torch.equal(base, torch.from_numpy(data.predictions[[1, 0]])))
        expected = torch.from_numpy(data.images[[1, 0]]).permute(0, 3, 1, 2).contiguous().float().div_(255)
        self.assertTrue(torch.equal(target, expected))
        self.assertTrue(torch.equal(target[1, :, 0, 0], torch.tensor([0., 1., 2.]).div_(255)))
        base.zero_()
        target.zero_()
        self.assertTrue(np.array_equal(data.images, before[0]))
        self.assertTrue(np.array_equal(data.predictions, before[1]))
        with self.assertRaises(ValueError):
            data.batch([0], "cpu", 64)

    def test_recipe_rejects_invalid_scope_schedule_and_weights(self):
        for args in ({"purpose":"formal"}, {"warmup_steps":5000}, {"micro_batch":65},
                     {"gradient_weight":float("nan")}, {"ema_decay":1.}, {"precision":"fp16"}):
            with self.assertRaises(ValueError):
                RefinerConfig(**args)


if __name__ == "__main__":
    unittest.main()
