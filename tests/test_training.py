"""Recipe boundaries and meaningful CPU tests of training/EMA/resume semantics."""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

from training.config import TrainConfig, learning_rate

ROOT = Path(__file__).resolve().parents[1]
HAS_RUNTIME = all(importlib.util.find_spec(name) is not None for name in ("numpy", "torch"))
if HAS_RUNTIME:
    import numpy as np
    import torch
    from training.core import (BatchStream, EMA, Trainer, atomic_save, load_checkpoint,
                               restore_rng, rng_state, seed_everything)
    from training.data import CachedSplit, prepare_batch
    from training.loss import RenderLoss

    class PerceptualFixture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))
            self.seen = None

        def forward(self, prediction, target):
            self.seen = prediction, target
            return (prediction - target).square().mean(dim=(1, 2, 3), keepdim=True) * self.scale

    class TinyModel(torch.nn.Module):
        def __init__(self, stochastic=False):
            super().__init__()
            self.noise = torch.nn.Dropout(0.2 if stochastic else 0)
            self.linear = torch.nn.Linear(62, 48)

        def forward(self, inputs):
            return self.linear(self.noise(inputs)).sigmoid().reshape(-1, 3, 4, 4)

    class TinyData:
        size = 5

        def batch(self, indices, device, image_size):
            scene = torch.arange(5 * 62, dtype=torch.float32).reshape(5, 62) / 310
            target = torch.arange(5 * 48, dtype=torch.float32).reshape(5, 3, 4, 4) / 240
            return scene[indices].to(device), target[indices].to(device)


class RecipeTests(unittest.TestCase):
    def test_assignment_defaults(self):
        config = TrainConfig()
        self.assertEqual((config.total_steps, config.batch_size, config.warmup_steps), (40000, 64, 1000))
        self.assertEqual((config.lpips_weight, config.ema_decay, config.validation_every), (0.15, 0.999, 2000))
        self.assertEqual((config.learning_rate, config.weight_decay, config.betas, config.grad_clip),
                         (2e-4, 0.01, (0.9, 0.999), 1.0))

    def test_lr_endpoints_and_warmup(self):
        config = TrainConfig()
        self.assertAlmostEqual(learning_rate(1, config), 2e-7)
        self.assertAlmostEqual(learning_rate(1000, config), 2e-4)
        self.assertAlmostEqual(learning_rate(40000, config), 1e-5)
        self.assertGreater(learning_rate(1000, config), learning_rate(1001, config))

    def test_cosine_is_monotone_after_warmup(self):
        config = TrainConfig(total_steps=10, warmup_steps=2)
        rates = [learning_rate(step, config) for step in range(2, 11)]
        self.assertTrue(all(a >= b for a, b in zip(rates, rates[1:])))
        config = replace(config, warmup_steps=0)
        self.assertAlmostEqual(learning_rate(1, config), config.learning_rate)

    def test_json_round_trip(self):
        config = TrainConfig()
        self.assertEqual(TrainConfig(**json.loads(json.dumps(config.to_dict()))).to_dict(), config.to_dict())

    def test_invalid_recipe_and_step_rejected(self):
        for changes in ({"batch_size": 0}, {"warmup_steps": 40000}, {"micro_batch": 65},
                        {"precision": "fp16"}, {"learning_rate": float("nan")}, {"ema_decay": 1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                TrainConfig(**changes)
        for step in (0, 40001):
            with self.assertRaises(ValueError):
                learning_rate(step, TrainConfig())

    def test_formal_split_limits_and_debug_resolution_rejected(self):
        for changes in ({"image_size": 64}, {"train_limit": 8}, {"validation_limit": 4}):
            with self.assertRaises(ValueError):
                TrainConfig(**changes)


@unittest.skipUnless(HAS_RUNTIME, "Existing cluster NumPy/PyTorch required; do not install locally")
class TrainingStateTests(unittest.TestCase):
    def setUp(self):
        seed_everything(4281)
        scratch = ROOT / "outputs/training_check/unit_scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.config = TrainConfig(purpose="smoke", image_size=64, precision="fp32", total_steps=6,
                                  warmup_steps=2, batch_size=3, micro_batch=2, validation_every=2)

    def trainer(self, config=None, stochastic=False):
        return Trainer(TinyModel(stochastic), RenderLoss(PerceptualFixture()), config or self.config,
                       TinyData(), TinyData(), "cpu", {"fixture": "training_test_v1"})

    def assert_tree_equal(self, first, second):
        if torch.is_tensor(first):
            self.assertTrue(torch.equal(first, second))
        elif isinstance(first, dict):
            self.assertEqual(first.keys(), second.keys())
            for key in first:
                self.assert_tree_equal(first[key], second[key])
        elif isinstance(first, (list, tuple)):
            self.assertEqual(len(first), len(second))
            for a, b in zip(first, second):
                self.assert_tree_equal(a, b)
        else:
            self.assertEqual(first, second)

    def test_stream_coverage_and_cross_epoch_resume(self):
        stream = BatchStream(5, 4281)
        self.assertEqual(sorted(stream.next(5)), list(range(5)))
        stream.next(2)
        saved = stream.state_dict()
        expected = stream.next(11)
        restored = BatchStream(5, 123)
        restored.load_state_dict(saved)
        self.assertEqual(restored.next(11), expected)

    def test_rng_round_trip_includes_python_numpy_torch(self):
        saved = rng_state()
        expected = random.random(), np.random.rand(), torch.rand(3)
        restore_rng(saved)
        actual = random.random(), np.random.rand(), torch.rand(3)
        self.assertEqual(expected[:2], actual[:2])
        self.assertTrue(torch.equal(expected[2], actual[2]))

    def test_ema_equation_and_frozen_eval(self):
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(2)
        ema = EMA(model, 0.999)
        with torch.no_grad():
            model.weight.fill_(4)
        ema.update(model)
        self.assertAlmostEqual(ema.model.weight.item(), 2.002, places=6)
        self.assertFalse(ema.model.training)
        self.assertFalse(ema.model.weight.requires_grad)

    def test_loss_scaling_and_frozen_perceptual_parameters(self):
        perceptual = PerceptualFixture()
        loss = RenderLoss(perceptual)
        prediction = torch.ones(2, 3, 4, 4, requires_grad=True)
        target = torch.zeros_like(prediction)
        terms = loss(prediction, target)
        self.assertAlmostEqual(terms["loss"].item(), 1.6, places=6)
        torch.testing.assert_close(perceptual.seen[0], torch.ones_like(prediction))
        torch.testing.assert_close(perceptual.seen[1], -torch.ones_like(target))
        terms["loss"].backward()
        self.assertGreater(prediction.grad.abs().max().item(), 0)
        self.assertFalse(perceptual.scale.requires_grad)
        self.assertIsNone(perceptual.scale.grad)

    def test_partial_microbatch_matches_full_batch_update(self):
        seed_everything(4281)
        full = self.trainer(replace(self.config, micro_batch=3))
        full.update()
        seed_everything(4281)
        split = self.trainer(replace(self.config, micro_batch=2))
        split.update()
        for first, second in zip(full.model.parameters(), split.model.parameters()):
            torch.testing.assert_close(first, second, rtol=1e-5, atol=1e-6)

    def test_checkpoint_resume_matches_continuous_with_dropout_and_rng(self):
        trainer = self.trainer(stochastic=True)
        trainer.update()
        trainer.save(self.directory)
        trainer.update()
        expected = trainer.state_dict()
        fresh = self.trainer(stochastic=True)
        fresh.resume(self.directory)
        fresh.update()
        self.assert_tree_equal(expected, fresh.state_dict())

    def test_validation_uses_ema_and_best_never_regresses(self):
        trainer = self.trainer()
        class ConstantData(TinyData):
            def batch(self, ids, device, image_size):
                scene, target = super().batch(ids, device, image_size)
                return scene, torch.full_like(target, 0.5)
        trainer.validation_data = ConstantData()
        with torch.no_grad():
            for parameter in trainer.ema.model.parameters():
                parameter.zero_()
        trainer.step = 1
        self.assertAlmostEqual(trainer.validate()["mean_image_psnr"], 120)
        trainer.save(self.directory)
        self.assertEqual(trainer.best["step"], 1)
        with torch.no_grad():
            for parameter in trainer.ema.model.parameters():
                parameter.fill_(1)
        trainer.step = 2
        self.assertLess(trainer.validate()["mean_image_psnr"], 120)
        trainer.save(self.directory)
        self.assertEqual(trainer.best["step"], 1)
        best = load_checkpoint(self.directory / trainer.best["filename"])
        self.assertEqual(best["weights"], "EMA")
        self.assertTrue(all(torch.count_nonzero(value).item() == 0 for value in best["model"].values()))

    def test_config_or_provenance_mismatch_prevents_resume(self):
        trainer = self.trainer()
        trainer.update()
        trainer.save(self.directory)
        for changed in (self.trainer(replace(self.config, batch_size=4)), self.trainer()):
            if changed.config == self.config:
                changed.provenance = {"fixture": "changed"}
            with self.assertRaises(ValueError):
                changed.resume(self.directory)

    def test_interrupted_atomic_save_preserves_previous_checkpoint(self):
        path = self.directory / "latest.pt"
        atomic_save(path, {"step": 1})
        def interrupted(state, stream):
            stream.write(b"partial")
            raise OSError("simulated interrupted write")
        with mock.patch("training.core.torch.save", side_effect=interrupted), self.assertRaises(OSError):
            atomic_save(path, {"step": 2})
        self.assertEqual(load_checkpoint(path), {"step": 1})

    def test_batch_orientation_scaling_debug_average_and_sources_unchanged(self):
        images = np.zeros((2, 128, 128, 3), dtype=np.uint8)
        images[0, 0, 0] = [255, 128, 0]
        inputs = np.arange(124, dtype=np.float32).reshape(2, 62)
        before = images.copy(), inputs.copy()
        scene, target = prepare_batch(images, inputs, [0], "cpu", 128)
        self.assertEqual(tuple(target.shape), (1, 3, 128, 128))
        torch.testing.assert_close(target[0, :, 0, 0], torch.tensor([1., 128/255, 0.]))
        _, debug = prepare_batch(images, inputs, [0], "cpu", 64)
        torch.testing.assert_close(debug[0, :, 0, 0], target[0, :, :2, :2].mean((1, 2)))
        scene.zero_()
        self.assertTrue(np.array_equal(before[0], images))
        self.assertTrue(np.array_equal(before[1], inputs))

    def test_test_and_ood_splits_rejected_before_file_access(self):
        for split in ("test", "ood"):
            with self.assertRaises(ValueError):
                CachedSplit(self.directory / "does_not_exist", split)


if __name__ == "__main__":
    unittest.main()
