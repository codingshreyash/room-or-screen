"""Frame masking, held-out inputs, convolution and ordering checks."""
import unittest

import numpy as np
import torch

from room_or_screen.nonlinear_train import columns
from room_or_screen.temporal_eval import frame_scores, permutations
from room_or_screen.temporal_inputs import moments
from room_or_screen.temporal_train import (
    KERNELS,
    TemporalCNN,
    convolve,
    frame_stats,
    normalize_frames,
    fit_frames,
)
from room_or_screen.temporal_verify import native_scores


class Temporal(unittest.TestCase):
    def test_convolutions_match_pytorch_forward_and_backward(self):
        for kernel in KERNELS.values():
            layer = torch.nn.Conv1d(8, 8, kernel, padding=kernel // 2).double()
            x = torch.randn(2, 5, 26, 8, dtype=torch.float64, requires_grad=True)
            y = convolve(x, layer)
            expected = (
                layer(x.flatten(0, 1).transpose(1, 2)).transpose(1, 2).reshape_as(y)
            )
            torch.testing.assert_close(y, expected)
            grad = torch.randn_like(y)
            params = (x, layer.weight, layer.bias)
            torch.testing.assert_close(
                torch.autograd.grad(y, params, grad),
                torch.autograd.grad(expected, params, grad),
            )

    def test_pointwise_readout_ignores_frame_order(self):
        torch.manual_seed(652)
        x = torch.randn(10, 26, 16)
        order = torch.randperm(26)
        for name, kernel in KERNELS.items():
            model = TemporalCNN(kernel, dim=16).eval()
            a, b = model(x)[1], model(x[:, order])[1]
            if name == "pointwise":
                torch.testing.assert_close(a, b)
            else:
                self.assertGreater((a - b).abs().max().item(), 1e-5)

    def test_frame_statistics_exclude_held_speakers_and_tvs(self):
        frames = torch.randn(60, 26, 8)
        ids = torch.arange(60).view(10, 6)
        for fold in range(4):
            train = ids[:7, columns(fold)]
            x = torch.full_like(frames, 1e5)
            x[train] = frames[train]
            mean, scale = frame_stats(x, train)
            batch = frames[train]
            torch.testing.assert_close(mean, batch.mean((0, 1, 2)))
            torch.testing.assert_close(scale, batch.std((0, 1, 2), correction=0))
            z = normalize_frames(x, train, mean, scale)
            torch.testing.assert_close(z, (batch - mean) / scale)
            torch.testing.assert_close(x[train], batch)

    def test_frame_summaries_keep_layer_order(self):
        x = np.random.default_rng(883).normal(size=(5, 26, 3072))
        summary = moments(x)
        for i, block in enumerate(np.split(x, 3, axis=-1)):
            np.testing.assert_allclose(summary[:, i, :1024], block.mean(1))
            np.testing.assert_allclose(summary[:, i, 1024:], block.std(1))

    def test_held_frame_values_do_not_affect_training(self):
        frames = torch.randn(60, 26, 8)
        ids = torch.arange(60).view(10, 6)[:, columns(1)]
        a = fit_frames(ids[:7], 347, 4, ids[7:], frames=frames, kernel=3)
        frames[torch.arange(60).view(10, 6)[:, 3]] += 1000
        b = fit_frames(ids[:7], 347, 4, ids[7:], frames=frames, kernel=3)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (1, 3, 5))

    def test_scores_match_native_convolution_on_all_folds(self):
        x = np.random.default_rng(130).normal(size=(9, 34, 26, 12)).astype("f4")
        order = permutations("paired", len(x))
        np.testing.assert_array_equal(
            np.sort(order), np.tile(np.arange(26), (len(x), 1))
        )
        params = {}
        for name, kernel in KERNELS.items():
            weights = [TemporalCNN(kernel, dim=12).state_dict() for _ in range(4)]
            params[name, 347] = dict(
                mean=np.ones((4, 12)),
                scale=np.full((4, 12), 2.0),
                **{
                    key: np.stack([m[key].numpy() for m in weights])
                    for key in weights[0]
                },
            )
        y = frame_scores(x, params, order)
        other = native_scores(x, params, order)
        for k in y:
            np.testing.assert_allclose(y[k], other[k], rtol=1e-10, atol=1e-10)
