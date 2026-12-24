"""Alignment, likelihood and causal-inference guards. No files or simulator needed."""

import unittest

import torch

from src.models.rnn import RNNModel
from src.wm2018.controller import solve
from src.wm2018.evaluate import predict
from src.wm2018.mixture import MixtureRNN
from src.wm2018.train import chunks


class TestDynamics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(144)
        torch.set_num_threads(1)

    def test_conditioning_and_time_alignment(self):
        inputs = torch.randn(4, 32, 32)
        controls = torch.randn(4, 41, 3)
        for model, is_mdn in [(RNNModel(), False), (MixtureRNN(), True)]:
            future = controls[:, 31:].clone()
            y = predict(model, inputs, controls[:, :31], future, is_mdn)
            self.assertEqual(tuple(y.shape), (4, 10, 32))
            if is_mdn:
                params, _ = model(inputs, controls[:, :32])
                first = model.mean(params, inputs)[:, -1]
            else:
                first = model(torch.cat([inputs, controls[:, :32]], dim=-1))[:, -1]
            torch.testing.assert_close(y[:, 0], first, atol=1e-5, rtol=1e-5)
            future[:, 4, 1] += 1
            other = predict(model, inputs, controls[:, :31], future, is_mdn)
            torch.testing.assert_close(y[:, :4], other[:, :4])
            self.assertGreater(float((y[:, 4] - other[:, 4]).detach().abs().max()), 0)

    def test_proper_density_and_gradient(self):
        net = MixtureRNN()
        net.step.copy_(torch.linspace(0.003, 0.04, 32))
        z = torch.randn(3, 4, 32)
        a = torch.randn(3, 4, 3)
        y = z + torch.randn_like(z) * 0.01
        params, _ = net(z, a)
        logits, center, logs = params
        p = torch.distributions
        loc = z[..., None] + net.step[:, None] * center
        sd = net.step[:, None] * logs.exp()
        ref = p.MixtureSameFamily(p.Categorical(logits=logits), p.Normal(loc, sd))
        loss = net.nll(params, z, y)
        torch.testing.assert_close(loss, -ref.log_prob(y).mean(), rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(net.mean(params, z), ref.mean, atol=1e-6, rtol=1e-5)
        self.assertEqual(net.sample(params, z).shape, z.shape)
        self.assertRaises(ValueError, net.sample, params, z, 0)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_tracks_never_leak(self):
        for i in range(15):
            blocks = chunks([torch.zeros(107, 35), torch.ones(67, 35)], i)
            self.assertEqual(blocks.shape[1:], (33, 35))
            self.assertTrue(torch.all(blocks[:, 1:] == blocks[:, :-1]))

    def test_batch_and_live_memory_are_identical(self):
        net = MixtureRNN()
        z = torch.randn(1, 31, 32)
        a = torch.randn(1, 31, 3)
        h, _ = net.history(z[:, :-1], a[:, :-1])
        before = torch.cat([torch.zeros_like(h[:, :1]), h], dim=1)
        state = None
        for t in range(31):
            v = torch.zeros(256) if state is None else state[0][0, 0]
            torch.testing.assert_close(before[0, t], v, atol=1e-6, rtol=1e-5)
            _, state = net.history(z[:, t : t + 1], a[:, t : t + 1], state)

    def test_folded_ridge(self):
        x = torch.randn(100, 6, dtype=torch.float64) * 3 + 1
        y = x @ torch.randn(6, 3, dtype=torch.float64) + 3
        fit, _ = solve((x[:80], y[:80]), (x[80:], y[80:]))
        self.assertLess(
            float((x.float() @ fit["weight"].T + fit["bias"] - y).abs().mean()), 0.02
        )


if __name__ == "__main__":
    unittest.main()
