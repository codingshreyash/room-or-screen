"""Training-only calibration, route selection and target constraints."""
import itertools
import unittest

import numpy as np

from room_or_screen.fusion_eval import SOUNDS
from room_or_screen.layer_eval import FOLDS
from room_or_screen.nonlinear_train import SEEDS
from room_or_screen.sound_thresholds import (
    RULES,
    candidates,
    choose_together,
    decisions,
    fit_rules,
    independently,
)
from room_or_screen.threshold_eval import classify


class Thresholds(unittest.TestCase):
    def test_separate_cutoffs_do_not_split_ties(self):
        labels = np.array(SOUNDS)
        scores = np.array([[12, 1, 1, 2], [0, 5, 6, 7]], dtype=float)
        separate = independently(scores, labels, [2, 2])
        self.assertEqual((scores[0, 1:] > separate[0]).sum(), 3)
        self.assertEqual((scores[1, 1:] > separate[1]).sum(), 2)
        scores[:, 0] *= -99
        np.testing.assert_array_equal(separate, independently(scores, labels, [2, 2]))
        for values in [[1.0, 1.0, 2.0], [0.2, 0.2, 0.2]]:
            totals = [int((np.array(values) > c).sum()) for c in candidates(values)]
            self.assertEqual((totals[0], totals[-1]), (len(values), 0))

    def test_separate_sounds_preserve_counts_when_correctly_routed(self):
        labels = np.array(["Gunshot", "Gunshot", "Screaming", "Screaming"])
        scores = np.array([[0.4, 0.1, 0.2], [0, 0.3, 0.4], [0.3, 1, 2], [0.5, 3, 4]])
        route = np.broadcast_to((labels == "Gunshot")[:, None], scores.shape)
        baseline = np.array([[0.4, 0, 1], [0, 1, 0], [0, 1, 1], [0, 0, 0]])
        cuts = fit_rules(baseline, scores, labels, route, 0.5, 0.5)
        np.testing.assert_allclose(cuts["separate"], [0.25, 2.5])
        np.testing.assert_allclose(cuts["shared"], [0.25, 0.25])
        after = decisions(scores, route, cuts["separate"])
        for event in SOUNDS:
            self.assertEqual(after[labels == event, 1:].sum(), 2)

    def test_joint_search_matches_brute_force_including_router_errors(self):
        rng = np.random.default_rng(72)
        labels = np.repeat(SOUNDS, 5)
        for _ in range(10):
            x = rng.normal(size=(10, 4))
            predicted = rng.random(x.shape) > 0.5
            need = np.array([9, 10])
            old = np.array([1, 3])
            separate = independently(x, labels, need)
            cuts = choose_together(x, labels, predicted, need, old, separate)
            best = None
            for pair in itertools.product(
                *(candidates(x[:, 1:][m[:, 1:]]) for m in (predicted, ~predicted))
            ):
                flag = x > np.where(predicted, *pair)
                tp = np.array([flag[labels == s, 1:].sum() for s in SOUNDS])
                if np.any(tp < need):
                    continue
                fp = np.array([flag[labels == s, 0].sum() for s in SOUNDS])
                key = (
                    (fp - old).max(),
                    fp.sum(),
                    ((np.array(pair) - separate) ** 2).sum(),
                )
                if best is None or key < best[0]:
                    best = (key, pair)
            np.testing.assert_array_equal(cuts, best[1])

    def test_each_mix_gets_its_own_predicted_threshold(self):
        rng = np.random.default_rng(91)
        route = rng.random((2, len(FOLDS), 7)) > 0.5
        x = {"gunshot": route}
        cuts = {}
        for seed in SEEDS:
            values = np.broadcast_to(FOLDS[None, :, None], route.shape)
            x[f"pointwise_{seed}"] = values
            x[f"frequency_{seed}"] = values
            for rule in RULES:
                cuts[f"{rule}_{seed}"] = np.arange(4)[:, None] + np.array([[-0.1, 0.0]])
        flags = classify(x, cuts)
        for v in flags.values():
            np.testing.assert_array_equal(v, route)
