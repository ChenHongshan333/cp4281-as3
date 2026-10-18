"""Reference-model semantics; tiny CPU configurations except the meta parameter count."""

import importlib.util
import io
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from models.query_token import (ConditionTokenizer, CrossAttention, HeadRMSNorm,
                                    QueryBlock, QueryTokenRenderer, SelfAttention,
                                    patches_to_image, sine_cosine_grid)


@unittest.skipUnless(HAS_TORCH, "Use existing cluster vipe PyTorch; do not install locally")
class QueryTokenTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4281)

    def tiny(self):
        return QueryTokenRenderer(width=24, depth=2, heads=3, image_size=64)

    def test_required_defaults_and_parameter_count(self):
        with torch.device("meta"):
            model = QueryTokenRenderer()
        self.assertEqual(sum(value.numel() for value in model.parameters()), 24_693_040)
        spec = model.architecture()
        self.assertEqual((spec["width"], spec["depth"], spec["heads"], spec["query_tokens"]),
                         (384, 10, 6, 1024))
        self.assertEqual(len(model.blocks), 10)
        self.assertEqual(tuple(model.queries.shape), (1, 1024, 384))
        self.assertEqual(model.patch_head.out_features, 48)
        self.assertFalse(model.position.requires_grad)
        self.assertIn("position", model.state_dict())

    def test_camera_scalar_and_light_slices(self):
        tokenizer = ConditionTokenizer(24)
        scene = torch.arange(124, dtype=torch.float32).reshape(2, 62)
        captured = {}
        handles = []
        for name in ("camera", "ambient", "roughness", "light"):
            def hook(module, inputs, key=name):
                captured[key] = inputs[0].detach().clone()
            handles.append(getattr(tokenizer, name).register_forward_pre_hook(hook))
        try:
            self.assertEqual(tuple(tokenizer(scene).shape), (2, 7, 24))
        finally:
            for handle in handles:
                handle.remove()
        torch.testing.assert_close(captured["camera"], scene[:, :8], rtol=0, atol=0)
        torch.testing.assert_close(captured["ambient"], scene[:, 8:9], rtol=0, atol=0)
        torch.testing.assert_close(captured["roughness"], scene[:, 9:10], rtol=0, atol=0)
        for slot in range(4):
            torch.testing.assert_close(captured["light"][:, slot], scene[:, 10+13*slot:23+13*slot],
                                       rtol=0, atol=0)

    def test_light_mlp_is_shared_and_slot_embeddings_are_distinct(self):
        tokenizer = ConditionTokenizer(24)
        scene = torch.zeros(2, 62)
        lights = scene[:, 10:].reshape(2, 4, 13)
        light_content = tokenizer.light(lights)
        for slot in range(1, 4):
            torch.testing.assert_close(light_content[:, 0], light_content[:, slot], rtol=0, atol=0)
        tokens = tokenizer(scene)
        difference = tokenizer.slot_embedding[:, 4] - tokenizer.slot_embedding[:, 3]
        torch.testing.assert_close(tokens[:, 4] - tokens[:, 3], difference.expand(2, -1),
                                   rtol=1e-5, atol=1e-7)
        self.assertGreater(float(difference.abs().max()), 0)

    def test_position_grid_orientation_and_origin(self):
        position = sine_cosine_grid(3, 8)[0]
        torch.testing.assert_close(position[0], torch.tensor([0., 0., 1., 1., 0., 0., 1., 1.]))
        # Moving right changes only x features; moving down changes only y features.
        torch.testing.assert_close(position[1, 4:], position[0, 4:], rtol=0, atol=0)
        torch.testing.assert_close(position[3, :4], position[0, :4], rtol=0, atol=0)
        self.assertFalse(torch.equal(position[1, :4], position[0, :4]))
        self.assertFalse(torch.equal(position[3, 4:], position[0, 4:]))

    def test_patch_assembly_has_correct_pixels_and_rgb_channels(self):
        patches = torch.empty(2, 4, 12)
        for batch in range(2):
            for token in range(4):
                for y in range(2):
                    for x in range(2):
                        for channel in range(3):
                            patches[batch, token, (y*2+x)*3+channel] = (
                                batch*1000 + (token//2*2+y)*100 + (token%2*2+x)*10 + channel)
        image = patches_to_image(patches, 2, 2)
        self.assertEqual(tuple(image.shape), (2, 3, 4, 4))
        for batch in range(2):
            for channel in range(3):
                for y in range(4):
                    for x in range(4):
                        self.assertEqual(image[batch, channel, y, x].item(),
                                         batch*1000+y*100+x*10+channel)

    def test_rmsnorm_matches_formula_and_handles_zero(self):
        norm = HeadRMSNorm(4).double()
        value = torch.tensor([[[[1., -2., 3., -4.], [0., 0., 0., 0.]]]], dtype=torch.float64)
        with torch.no_grad():
            norm.weight.copy_(torch.tensor([1., 2., 3., 4.], dtype=torch.float64))
        expected = value / torch.sqrt(value.square().mean(-1, keepdim=True) + 1e-6) * norm.weight
        torch.testing.assert_close(norm(value), expected, rtol=1e-12, atol=1e-12)
        self.assertTrue(torch.isfinite(norm(value)).all().item())

    def test_rmsnorm_retains_bfloat16_dtype_and_finite_gradients(self):
        norm = HeadRMSNorm(4)
        value = torch.full((2, 3, 4), 1000., dtype=torch.bfloat16, requires_grad=True)
        output = norm(value)
        self.assertEqual(output.dtype, torch.bfloat16)
        output.float().sum().backward()
        self.assertTrue(torch.isfinite(value.grad).all().item())
        self.assertTrue(torch.isfinite(norm.weight.grad).all().item())

    def test_cross_attention_matches_explicit_softmax(self):
        module = CrossAttention(24, 3).double()
        queries, context = torch.randn(2, 5, 24, dtype=torch.float64), torch.randn(2, 7, 24, dtype=torch.float64)
        query = module.query(queries).reshape(2, 5, 3, 8).transpose(1, 2)
        key, value = module.key_value(context).reshape(2, 7, 2, 3, 8).permute(2, 0, 3, 1, 4)
        query = query / (query.square().mean(-1, keepdim=True) + 1e-6).sqrt() * module.query_norm.weight
        key = key / (key.square().mean(-1, keepdim=True) + 1e-6).sqrt() * module.key_norm.weight
        weights = torch.softmax(torch.einsum("bhqd,bhkd->bhqk", query, key) / 8**0.5, dim=-1)
        attended = torch.einsum("bhqk,bhkd->bhqd", weights, value).transpose(1, 2).reshape(2, 5, 24)
        torch.testing.assert_close(module(queries, context), module.output(attended), rtol=1e-10, atol=1e-10)

    def test_self_attention_matches_cross_attention_with_same_weights(self):
        attention, cross = SelfAttention(24, 3), CrossAttention(24, 3)
        with torch.no_grad():
            cross.query.weight.copy_(attention.query_key_value.weight[:24])
            cross.query.bias.copy_(attention.query_key_value.bias[:24])
            cross.key_value.weight.copy_(attention.query_key_value.weight[24:])
            cross.key_value.bias.copy_(attention.query_key_value.bias[24:])
        cross.output.load_state_dict(attention.output.state_dict())
        value = torch.randn(2, 5, 24)
        torch.testing.assert_close(attention(value), cross(value, value), rtol=1e-5, atol=1e-6)

    def test_block_order_and_pre_normalization(self):
        block = QueryBlock(24, 3)
        calls, handles = [], []
        for name in ("cross_query_norm", "cross_condition_norm", "cross_attention", "self_norm",
                     "self_attention", "mlp_norm", "mlp"):
            def hook(module, inputs, output, key=name):
                calls.append(key)
            handles.append(getattr(block, name).register_forward_hook(hook))
        try:
            block(torch.randn(1, 5, 24), torch.randn(1, 7, 24))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(calls, ["cross_query_norm", "cross_condition_norm", "cross_attention",
                                 "self_norm", "self_attention", "mlp_norm", "mlp"])

    def test_output_shape_range_and_input_preservation(self):
        model = self.tiny()
        scene = torch.randn(2, 62)
        before = scene.clone()
        output = model(scene)
        self.assertEqual(tuple(output.shape), (2, 3, 64, 64))
        self.assertTrue(torch.isfinite(output).all().item())
        self.assertTrue(((output >= 0) & (output <= 1)).all().item())
        torch.testing.assert_close(scene, before, rtol=0, atol=0)

    def test_repeated_train_and_eval_forward_have_no_rng_consumption(self):
        model = self.tiny()
        scene = torch.randn(1, 62)
        rng = torch.get_rng_state().clone()
        with torch.no_grad():
            first = model(scene)
            second = model(scene)
            model.eval()
            third = model(scene)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(first, third))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_batch_samples_do_not_influence_each_other(self):
        model = self.tiny().eval()
        scene = torch.randn(2, 62)
        with torch.no_grad():
            together = model(scene)
            alone = model(scene[:1])
        torch.testing.assert_close(together[:1], alone, rtol=1e-5, atol=1e-6)

    def test_condition_and_all_parameters_receive_finite_gradients(self):
        model = self.tiny()
        scene = torch.randn(1, 62, requires_grad=True)
        model(scene).square().mean().backward()
        self.assertTrue(torch.isfinite(scene.grad).all().item())
        self.assertGreater(float(scene.grad.abs().max()), 0)
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)

    def test_state_dict_round_trip_preserves_exact_outputs(self):
        model = self.tiny().eval()
        scene = torch.randn(1, 62)
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        restored = self.tiny().eval()
        restored.load_state_dict(torch.load(stream, weights_only=True), strict=True)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(scene), restored(scene)))

    def test_invalid_dimensions_and_inputs_are_rejected(self):
        for settings in ({"width": 25}, {"heads": 5}, {"depth": 0}, {"image_size": 96}, {"width": True}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                QueryTokenRenderer(**settings)
        model = self.tiny()
        for shape in ((62,), (1, 61), (0, 62), (1, 1, 62)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                model(torch.zeros(shape))
        with self.assertRaises(TypeError):
            model(torch.zeros(1, 62, dtype=torch.int64))
        with self.assertRaises(ValueError):
            patches_to_image(torch.zeros(1, 3, 48), 2)


if __name__ == "__main__":
    unittest.main()
