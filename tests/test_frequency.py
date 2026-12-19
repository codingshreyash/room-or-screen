"""Physical frequency measurements and independent frequency pooling checks."""
import unittest

import numpy as np
import torch

from room_or_screen.frequency_calibration import limits
from room_or_screen.frequency_check import native_bands
from room_or_screen.frequency_inputs import HOP, bands
from room_or_screen.frequency_train import BANDS, frequency_weights
from room_or_screen.hybrid_eval import FREQUENCY, band_weights, score_frames
from room_or_screen.hybrid_verify import score_native
from room_or_screen.layer_eval import FOLDS
from room_or_screen.nonlinear_train import columns
from room_or_screen.temporal_train import TemporalCNN, fit_frames


class Frequency(unittest.TestCase):
    def test_tones_in_four_different_bands(self):
        t = np.arange(32000) / 16000
        x = np.sin(2 * np.pi * np.array([500, 1000, 1800, 2600])[:, None] * t)
        a = bands(x)
        self.assertEqual(a.shape, (4, 26, 4))
        np.testing.assert_array_equal(a[:, 1:-1].mean(1).argmax(-1), np.arange(4))
        np.testing.assert_allclose(a, native_bands(x), atol=1e-9)

    def test_alignment_at_first_interior_and_last_frame(self):
        x = np.zeros((3, 32000))
        x[0, 0] = x[1, 10 * HOP] = x[2, -1] = 1
        np.testing.assert_array_equal(bands(x).sum(-1).argmax(-1), [0, 10, 25])

    def test_each_band_has_its_own_time_weights(self):
        a = torch.zeros(2, 26, 4, dtype=torch.float64)
        for j in range(4):
            a[0, j, j] = 1 + j
        for name in BANDS:
            w = frequency_weights(a, name)
            np.testing.assert_allclose(
                w.numpy(), band_weights(a.numpy(), name), atol=1e-12
            )
            torch.testing.assert_close(w.sum(1), torch.ones_like(w[:, 0]))
            torch.testing.assert_close(w[1], torch.full_like(w[1], 1 / 26))
            if name == "broadband":
                self.assertEqual(w.size(-1), 1)
                self.assertEqual(w[0, :, 0].argmax(), 3)
            else:
                torch.testing.assert_close(
                    w[0].argmax(0), torch.arange(4).repeat_interleave(8)
                )
                torch.testing.assert_close(
                    w, frequency_weights(a * torch.arange(1, 5), name)
                )

    def test_scream_branch_ignores_spectral_changes(self):
        torch.manual_seed(34)
        net = TemporalCNN(1, 8, scores=1).eval()
        x = torch.randn(2, 26, 8)
        a = torch.rand(2, 26, 4)

        def predict(v):
            return net(
                x,
                torch.tensor([True, False]),
                gun_weights=frequency_weights(v, "frequency"),
            )[1]

        first, second = predict(a), predict(a.flip(1))
        self.assertGreater(abs(first[0] - second[0]).item(), 1e-5)
        torch.testing.assert_close(first[1], second[1])

    def test_held_out_tv_spectra_cannot_change_training_or_validation(self):
        torch.manual_seed(55)
        ids = torch.arange(60).view(10, 6)
        used = ids[:, columns(1)]
        frames = torch.randn(60, 26, 8)
        amplitudes = torch.rand(60, 26, 4)
        routes = torch.ones_like(used, dtype=torch.bool)

        def fit():
            return fit_frames(
                used[:7],
                347,
                4,
                used[7:],
                kernel=1,
                frames=frames,
                scores_per_frame=1,
                routes=(routes[:7], routes[7:]),
                gun_weights=frequency_weights(amplitudes, "frequency"),
            )

        before = fit()
        amplitudes[ids[:, 3]] = torch.nan
        np.testing.assert_array_equal(before, fit())
        amplitudes[used[7:]] = 0
        self.assertFalse(np.allclose(before, fit()))

    def test_calibration_keeps_each_sound_target_within_its_own_fold(self):
        labels = np.array(["Gunshot", "Screaming"])
        scores = np.array(
            [[[2.0, 1.0, 3.0], [2.0, 2.0, 4.0]], [[1.0, 0.0, 2.0], [0.0, 1.0, 3.0]]]
        )
        ref = dict(validation=scores.copy(), preserve=[2.0, 1.0])
        model = dict(validation=scores.copy())
        before = limits(ref, model, labels)
        np.testing.assert_allclose(before, [2.0, 1.0])
        model["validation"][1, 0, 1:] -= 5
        np.testing.assert_allclose(limits(ref, model, labels), [2.0, -4.0])
        model["validation"][:, :, 0] += 500
        np.testing.assert_allclose(limits(ref, model, labels), [2.0, -4.0])

    def test_independent_scores_match_training_forward_for_each_tv_group(self):
        rng = np.random.default_rng(47)
        x = rng.normal(size=(9, 34, 26, 8))
        a = rng.random((9, 34, 26, 4))
        r = rng.random((2, len(FOLDS), 9)) > 0.5
        for f in range(4):
            r[0, FOLDS == f] = r[0, FOLDS == f][0]
        known = rng.random(9) > 0.5
        nets = {}
        for name in BANDS:
            states = []
            for _ in range(4):
                model = TemporalCNN(1, 8, scores=1)
                torch.nn.init.normal_(model.attention[-1].weight)
                states.append(model.state_dict())
            nets[name, 347] = dict(
                mean=np.zeros((4, 8)),
                scale=np.ones((4, 8)),
                **{k: np.stack([s[k].numpy() for s in states]) for k in states[0]},
            )
        actual, both = score_frames(x, nets, r, a)
        native = score_native(x, nets, r, known, study=FREQUENCY, bands=a)
        for (name, seed), y in actual.items():
            np.testing.assert_allclose(y, native[name, seed], atol=1e-9, rtol=1e-9)
            np.testing.assert_allclose(
                np.where(known, *both[name, seed]),
                native[name + "_known", seed],
                atol=1e-9,
                rtol=1e-9,
            )
            for f in range(4):
                i = np.flatnonzero(FOLDS == f)[0]
                net = TemporalCNN(1, 8, scores=1).double().eval()
                net.load_state_dict(
                    {k: torch.tensor(nets[name, seed][k][f]) for k in net.state_dict()}
                )
                weights = frequency_weights(torch.tensor(a[:, i + 1]), name)
                out = net(
                    torch.tensor(x[:, i + 1]),
                    torch.tensor(r[1, i]),
                    gun_weights=weights,
                )[1]
                np.testing.assert_allclose(
                    y[1, i], out.detach().numpy(), atol=1e-9, rtol=1e-9
                )
