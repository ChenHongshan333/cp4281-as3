"""Identity, cross-patch coupling and restoration-loss controls."""

import importlib.util
import io
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from optional_artifacts.refiner import ResidualRefiner, residual_gradient_loss


@unittest.skipUnless(HAS_TORCH, "Use existing cluster vipe PyTorch; do not install locally")
class ResidualRefinerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(428104)

    def test_initial_identity_and_determinism(self):
        model = ResidualRefiner(width=4, image_size=8)
        base = torch.rand(2, 3, 8, 8)
        self.assertTrue(torch.equal(model(base), base))
        self.assertTrue(torch.equal(model(base), model.eval()(base)))

    def test_phase_direction_and_period(self):
        phase = ResidualRefiner(width=2, image_size=8).phase
        self.assertEqual(phase[0, :, 1, 2].tolist(), [0., -1., 1., 0.])
        self.assertTrue(torch.equal(phase[..., :4], phase[..., 4:]))
        self.assertTrue(torch.equal(phase[..., :4, :], phase[..., 4:, :]))

    def test_bounds_with_large_residuals(self):
        model = ResidualRefiner(width=2, image_size=8)
        with torch.no_grad():
            model.head.bias.copy_(torch.tensor([10., -10., 0.]))
        base = torch.full((1, 3, 8, 8), .5)
        out = model(base)
        self.assertTrue(torch.equal(out[:, 0], torch.ones_like(out[:, 0])))
        self.assertTrue(torch.equal(out[:, 1], torch.zeros_like(out[:, 1])))
        self.assertTrue(torch.equal(out[:, 2], base[:, 2]))

    def test_neighbor_across_patch_boundary_can_change_output(self):
        model = ResidualRefiner(width=1, image_size=8)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.convs[0].weight[0, 0, 1, 2] = 1
            for conv in model.convs[1:]:
                conv.weight[0, 0, 1, 1] = 1
            model.head.weight[0, 0, 1, 1] = 1
        base = torch.zeros(1, 3, 8, 8)
        changed = base.clone()
        changed[0, 0, 3, 4] = .5
        self.assertEqual(model(base)[0, 0, 3, 3].item(), 0.)
        self.assertGreater(model(changed)[0, 0, 3, 3].item(), 0.)

    def test_zero_head_then_hidden_gradients_after_update(self):
        model = ResidualRefiner(width=4, image_size=8)
        base = torch.full((1, 3, 8, 8), .4)
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        (model(base)-.6).square().mean().backward()
        self.assertGreater(model.head.weight.grad.abs().max().item(), 0.)
        self.assertEqual(model.convs[0].weight.grad.abs().max().item(), 0.)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        (model(base)-.6).square().mean().backward()
        self.assertGreater(model.convs[0].weight.grad.abs().max().item(), 0.)

    def test_checkpoint_round_trip_after_nonzero_correction(self):
        model = ResidualRefiner(width=4, image_size=8)
        with torch.no_grad():
            model.head.weight.normal_(std=.01)
        base = torch.rand(1, 3, 8, 8)
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        other = ResidualRefiner(width=4, image_size=8)
        other.load_state_dict(torch.load(stream, weights_only=True))
        self.assertTrue(torch.equal(model(base), other(base)))

    def test_gradient_loss_controls(self):
        target = torch.zeros(1, 3, 8, 8)
        self.assertEqual(residual_gradient_loss(target, target).item(), 0.)
        self.assertEqual(residual_gradient_loss(target+.25, target).item(), 0.)
        step = target.clone()
        step[..., 4:] = .5
        self.assertAlmostEqual(residual_gradient_loss(step, target).item(), .5/7/2, places=7)
        ramp = torch.arange(8, dtype=torch.float32).reshape(1, 1, 1, 8).expand_as(target)/8
        self.assertGreater(residual_gradient_loss(target, ramp).item(), 0.)

    def test_reject_wrong_shape_or_precision(self):
        model = ResidualRefiner(width=2, image_size=8)
        for base in (torch.zeros(1, 3, 4, 4), torch.zeros(1, 3, 8, 8).half()):
            with self.assertRaises(ValueError):
                model(base)

    def test_parameter_budget(self):
        model = ResidualRefiner()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 39907)
        self.assertLess(24693040 + sum(p.numel() for p in model.parameters()), 50_000_000)


if __name__ == "__main__":
    unittest.main()
