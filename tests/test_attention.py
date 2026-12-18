"""Attentive pooling, unchanged controls and independently scored held-out TVs."""
import unittest

import numpy as np
import torch

from room_or_screen.attention_eval import score_frames
from room_or_screen.attention_verify import score_native
from room_or_screen.temporal_train import ATTENTION, TemporalCNN, weighted_stats


class Attention(unittest.TestCase):
    def test_weighted_mean_and_population_deviation(self):
        z = torch.tensor([[[0.0, 3.0], [4.0, 3.0]]], requires_grad=True)
        w = torch.tensor([[[0.75], [0.25]]], requires_grad=True)
        h = weighted_stats(z, w)
        torch.testing.assert_close(h, torch.tensor([[1.0, 3.0, 3**0.5, 0.0]]))
        h.sum().backward()
        self.assertTrue(torch.isfinite(w.grad).all() and torch.isfinite(z.grad).all())

    def test_uniform_initialization_and_dropout_stream(self):
        x = torch.randn(7, 5, 26, 8)

        def first(scores):
            torch.manual_seed(347)
            net = TemporalCNN(1, 8, scores=scores)
            return net(x), torch.randperm(35)

        (h, y), batch = first(0)
        for size in ATTENTION.values():
            (z, pred), other = first(size)
            torch.testing.assert_close(z, h)
            torch.testing.assert_close(pred, y)
            torch.testing.assert_close(batch, other)

    def test_learned_weights_are_local_and_invariant_to_frame_order(self):
        torch.manual_seed(2)
        x = torch.randn(4, 26, 8)
        for size in ATTENTION.values():
            net = TemporalCNN(1, 8, scores=size).eval()
            _, pred = net(x)
            pred.sum().backward()
            self.assertGreater(net.attention[-1].weight.grad.abs().sum(), 0)
            torch.nn.init.normal_(net.attention[-1].weight)
            _, pred = net(x)
            torch.testing.assert_close(pred, net(x[:, torch.randperm(26)])[1])
            torch.testing.assert_close(pred[:1], net(x[:1])[1])

    def test_numpy_and_pytorch_agree_in_all_tv_groups(self):
        x = np.random.default_rng(6).normal(size=(9, 34, 26, 8)).astype("f4")
        nets = {}
        for name, size in ATTENTION.items():
            states = []
            for f in range(4):
                model = TemporalCNN(1, 8, scores=size)
                torch.nn.init.normal_(model.attention[-1].weight)
                states.append(model.state_dict())
            nets[name, 347] = dict(
                mean=np.zeros((4, 8)),
                scale=np.ones((4, 8)),
                **{k: np.stack([s[k].numpy() for s in states]) for k in states[0]},
            )
        a, b = score_frames(x, nets), score_native(x, nets)
        self.assertEqual(set(a), set(b))
        for (m, s), v in a.items():
            np.testing.assert_allclose(v, b[m, s], rtol=1e-9, atol=1e-9)
            if m.endswith("_effective"):
                self.assertTrue(((1 <= v) & (v <= 26)).all())
            if m.endswith("_peak"):
                self.assertTrue(((1 / 26 <= v) & (v <= 1)).all())
            if m in ATTENTION:
                self.assertFalse(np.allclose(v, a[m + "_equal", s]))
