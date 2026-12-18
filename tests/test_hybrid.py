"""Transient weighting, routing and independent replay scoring."""
import unittest

import numpy as np
import torch

from room_or_screen.hybrid_eval import route_clips, score_frames
from room_or_screen.hybrid_train import STRENGTHS, SoundRouter
from room_or_screen.hybrid_verify import native_routes, score_native
from room_or_screen.layer_eval import FOLDS
from room_or_screen.temporal_train import TemporalCNN, onset_weights


class Hybrid(unittest.TestCase):
    def test_changes_are_positive_and_the_first_frame_has_no_onset(self):
        z = torch.tensor([[[7.0, 0.0], [2.0, 3.0], [6.0, 2.0], [6.0, 2.0]]])
        energy = torch.tensor([0.0, 9.0, 16.0, 0.0]) / 25
        for strength in STRENGTHS.values():
            w = onset_weights(z, strength)
            torch.testing.assert_close(
                w.flatten(), (1 - strength) / 4 + strength * energy
            )

    def test_no_rise_falls_back_to_uniform_with_finite_gradients(self):
        z = torch.ones(2, 3, 26, 4, requires_grad=True)
        w = onset_weights(z, 1.0)
        torch.testing.assert_close(w, torch.full_like(w, 1 / 26))
        w.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_validation_routes_ignore_validation_labels(self):
        x = np.repeat([2.0, -2.0, 2.0, -2.0], 6)[:, None]
        labels = np.array(["Gunshot", "Screaming", "Screaming", "Gunshot"])
        train, held = torch.arange(24).reshape(4, 6)[:, :5].chunk(2)
        (a, b), (w, bias) = SoundRouter(x, labels).routes(train, held)
        torch.testing.assert_close(b, a)
        labels[2:] = labels[:2]
        x[2 * 6 - 1] = 1e8  # Excluded training TV.
        (_, c), (v, intercept) = SoundRouter(x, labels).routes(train, held)
        np.testing.assert_array_equal(v, w)
        self.assertEqual(intercept, bias)
        torch.testing.assert_close(c, b)

    def test_each_tv_and_reference_gets_its_own_route(self):
        rng = np.random.default_rng(764)
        x = rng.normal(size=(6, 11, 34, 8))
        p = dict(route_weight=rng.normal(size=(4, 24)), route_bias=rng.normal(size=4))
        r = route_clips(x, p)
        np.testing.assert_array_equal(r, native_routes(x, p))
        self.assertTrue((r[0] != r[1]).any())
        for fold in range(4):
            ref = r[0, FOLDS == fold]
            self.assertTrue(np.all(ref == ref[:1]))

    def test_both_branches_match_forward_in_all_four_brand_groups(self):
        torch.manual_seed(349)
        rng = np.random.default_rng(4)
        x = rng.normal(size=(9, 34, 26, 8))
        r = rng.random((2, len(FOLDS), len(x))) > 0.5
        for fold in range(4):
            r[0, FOLDS == fold] = r[0, FOLDS == fold][0]
        known = rng.random(len(x)) > 0.5
        nets = {}
        for name in STRENGTHS:
            states = []
            for fold in range(4):
                model = TemporalCNN(1, 8, scores=1)
                torch.nn.init.normal_(model.attention[-1].weight)
                states.append(model.state_dict())
            nets[name, 347] = dict(
                mean=np.zeros((4, 8)),
                scale=np.ones((4, 8)),
                **{k: np.stack([s[k].numpy() for s in states]) for k in states[0]},
            )
        actual, both = score_frames(x, nets, r)
        native = score_native(x, nets, r, known)
        for (m, s), score in actual.items():
            gun, scream = both[m, s]
            np.testing.assert_allclose(score, native[m, s], atol=1e-9, rtol=1e-9)
            np.testing.assert_allclose(
                np.where(known, gun, scream),
                native[m + "_known", s],
                atol=1e-9,
                rtol=1e-9,
            )
            for fold in range(4):
                net = TemporalCNN(1, 8, scores=1).double().eval()
                net.load_state_dict(
                    {k: torch.tensor(nets[m, s][k][fold]) for k in net.state_dict()}
                )
                i = np.flatnonzero(FOLDS == fold)[0]
                pred = net(
                    torch.tensor(x[:, i + 1]),
                    torch.tensor(r[1, i]),
                    strength=STRENGTHS[m],
                )[1]
                np.testing.assert_allclose(
                    score[1, i], pred.detach().numpy(), atol=1e-9, rtol=1e-9
                )
