"""Model 2 structural, conditioning, spatial and numerical checks on small CPU models."""

import importlib.util
import io
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from models.film_conv import (ConditionalResidualBlock, FiLMConvRenderer, FiLMNorm,
                                  SetConditionEncoder, upsample_features)


@unittest.skipUnless(HAS_TORCH, "Use existing cluster vipe PyTorch; do not install locally")
class FiLMConvTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4281)

    def tiny(self):
        return FiLMConvRenderer(condition_dim=16, channels=(32, 32, 24, 16, 8), image_size=64)

    def scene(self, count=4, batch=2):
        values = torch.randn(batch, 62)
        lights = values[:, 10:].reshape(batch, 4, 13)
        lights[:, :, 0] = 0
        lights[:, :count, 0] = 1
        lights[:, count:] = 0
        return values

    def test_defaults_and_parameter_limit(self):
        with torch.device("meta"):
            model = FiLMConvRenderer()
        count = sum(value.numel() for value in model.parameters())
        self.assertEqual(count, 17_466_499)
        self.assertLessEqual(count, 50_000_000)
        self.assertEqual(model.channels, (512, 256, 128, 64, 32))
        self.assertEqual((model.image_size, model.seed_size), (128, 8))
        self.assertEqual(model.rgb_head.kernel_size, (3, 3))
        self.assertFalse(model.architecture()["attention"])

    def test_global_slice_and_shared_light_inputs(self):
        encoder = SetConditionEncoder(16)
        scene = self.scene(3)
        captured, handles = {}, []
        for name in ("global_mlp", "light_mlp", "fuse"):
            def hook(module, inputs, key=name):
                captured[key] = inputs[0].detach().clone()
            handles.append(getattr(encoder, name).register_forward_pre_hook(hook))
        try:
            self.assertEqual(tuple(encoder(scene).shape), (2, 16))
        finally:
            for handle in handles:
                handle.remove()
        torch.testing.assert_close(captured["global_mlp"], scene[:, :10], rtol=0, atol=0)
        torch.testing.assert_close(captured["light_mlp"], scene[:, 10:].reshape(2, 4, 13), rtol=0, atol=0)
        torch.testing.assert_close(captured["fuse"][:, -1], torch.full((2,), 0.75), rtol=0, atol=0)

    def test_masked_sum_and_count_match_manual_calculation(self):
        encoder = SetConditionEncoder(16)
        for count in range(1, 5):
            lights = self.scene(count)[:, 10:].reshape(2, 4, 13)
            pooled, number = encoder.pool_lights(lights)
            expected = sum(encoder.light_mlp(lights[:, slot]) for slot in range(count))
            torch.testing.assert_close(pooled, expected, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(number, torch.full((2, 1), float(count)), rtol=0, atol=0)

    def test_inactive_light_content_has_no_effect(self):
        encoder = SetConditionEncoder(16)
        scene = self.scene(2)
        changed = scene.clone()
        lights = changed[:, 10:].reshape(2, 4, 13)
        lights[:, 2:, 1:] = 17
        torch.testing.assert_close(encoder(scene), encoder(changed), rtol=0, atol=0)

    def test_active_light_reversal_invariance(self):
        model = self.tiny().eval()
        with torch.no_grad():
            for count in range(1, 5):
                scene = self.scene(count, batch=1)
                changed = scene.clone()
                source = scene[:, 10:].reshape(1, 4, 13)
                changed[:, 10:].reshape(1, 4, 13)[:, :count] = source[:, :count].flip(1)
                torch.testing.assert_close(model(scene), model(changed), rtol=1e-5, atol=1e-6)

    def test_feature_replication_preserves_spatial_direction_and_gradients(self):
        features = torch.tensor([[[[1., 2.], [3., 4.]]]], requires_grad=True)
        expected = torch.tensor([[[[1., 1., 2., 2.], [1., 1., 2., 2.],
                                   [3., 3., 4., 4.], [3., 3., 4., 4.]]]])
        result = upsample_features(features)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        result.sum().backward()
        torch.testing.assert_close(features.grad, torch.full_like(features, 4.), rtol=0, atol=0)

    def test_film_channel_scale_and_offset(self):
        norm = FiLMNorm(8, 16)
        features, context = torch.randn(2, 8, 4, 4), torch.randn(2, 16)
        with torch.no_grad():
            norm.affine.weight.zero_()
            norm.affine.bias[:8].fill_(0.5)
            norm.affine.bias[8:].fill_(-0.25)
        torch.testing.assert_close(norm(features, context), 1.5 * norm.norm(features) - 0.25)
        self.assertFalse(norm.norm.affine)

    def test_decoder_stage_shapes(self):
        model = self.tiny()
        shapes, handles = [], []
        for block in model.blocks:
            handles.append(block.register_forward_hook(lambda module, inputs, output: shapes.append(tuple(output.shape))))
        try:
            self.assertEqual(tuple(model(self.scene()).shape), (2, 3, 64, 64))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(shapes, [(2, 32, 4, 4), (2, 32, 8, 8), (2, 24, 16, 16),
                                 (2, 16, 32, 32), (2, 8, 64, 64)])

    def test_residual_projection_preserves_size_and_gradients(self):
        block = ConditionalResidualBlock(16, 8, 16)
        features, context = torch.randn(2, 16, 5, 7, requires_grad=True), torch.randn(2, 16, requires_grad=True)
        output = block(features, context)
        self.assertEqual(tuple(output.shape), (2, 8, 5, 7))
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(features.grad).all().item())
        self.assertGreater(context.grad.abs().max().item(), 0)

    def test_output_range_and_input_preservation(self):
        model, scene = self.tiny(), self.scene()
        before = scene.clone()
        output = model(scene)
        self.assertTrue(torch.isfinite(output).all().item())
        self.assertTrue(((output >= 0) & (output <= 1)).all().item())
        torch.testing.assert_close(scene, before, rtol=0, atol=0)

    def test_repeated_train_eval_outputs_and_rng_state(self):
        model, scene = self.tiny(), self.scene(batch=1)
        rng = torch.get_rng_state().clone()
        with torch.no_grad():
            first, second = model(scene), model(scene)
            model.eval()
            third = model(scene)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(first, third))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_batch_samples_are_independent(self):
        model, scene = self.tiny().eval(), self.scene()
        with torch.no_grad():
            together, alone = model(scene), model(scene[:1])
        torch.testing.assert_close(together[:1], alone, rtol=1e-5, atol=1e-6)
        self.assertFalse(any(isinstance(module, torch.nn.modules.batchnorm._BatchNorm) for module in model.modules()))

    def test_all_parameters_and_inputs_receive_finite_gradients(self):
        model = self.tiny()
        scene = self.scene(batch=1).requires_grad_(True)
        model(scene).square().mean().backward()
        self.assertTrue(torch.isfinite(scene.grad).all().item())
        self.assertGreater(scene.grad.abs().max().item(), 0)
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)

    def test_state_dict_round_trip(self):
        model, scene = self.tiny().eval(), self.scene(batch=1)
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        restored = self.tiny().eval()
        restored.load_state_dict(torch.load(stream, weights_only=True), strict=True)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(scene), restored(scene)))

    def test_invalid_dimensions_and_inputs(self):
        for settings in ({"condition_dim": 0}, {"condition_dim": True}, {"image_size": 32},
                         {"channels": (32, 16)}, {"channels": (32, 24, 16, 8, 3)}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                FiLMConvRenderer(**settings)
        model = self.tiny()
        for shape in ((62,), (1, 61), (0, 62), (1, 1, 62)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                model(torch.zeros(shape))
        with self.assertRaises(TypeError):
            model(torch.zeros(1, 62, dtype=torch.int64))


if __name__ == "__main__":
    unittest.main()
