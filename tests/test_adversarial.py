"""Check adversarial gradients, training folds, and reserved recordings."""
import unittest
from functools import partial

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from room_or_screen.adversarial_train import RecordingHead, identities, reverse
from room_or_screen.audio import table
from room_or_screen.contrastive_train import contrastive
from room_or_screen.cue_inputs import comparison_pairs
from room_or_screen.nonlinear_train import fit


def speakers():
    files = {r["source"]: r for r in table("sources")}
    return np.array([files[r["source"]]["speaker"] for r in table("train")])


class Adversarial(unittest.TestCase):
    def test_reversal_changes_only_feature_gradient(self):
        x = torch.tensor([1.0, -2.0], requires_grad=True)
        w = torch.tensor([4.0, 5.0], requires_grad=True)
        value = reverse(x, 0.1)
        torch.testing.assert_close(value, x)
        (value * w).sum().backward()
        torch.testing.assert_close(w.grad, x)
        torch.testing.assert_close(x.grad, -0.1 * w)

    def test_identity_targets_are_local_to_each_fold(self):
        ids = speakers()
        for train, held in GroupKFold(4).split(ids, groups=ids):
            pairs, forbidden = identities(train)
            self.assertTrue(set(ids[train]).isdisjoint(ids[held]))
            self.assertEqual(pairs.shape, (len(train), 2))
            self.assertTrue((pairs[:, 0] != pairs[:, 1]).all())
            self.assertTrue((~forbidden[pairs[:, 0], pairs[:, 1]]).all())
            self.assertTrue((torch.bincount(pairs.flatten()) == 6).all())
            self.assertTrue(((~forbidden).sum(1) == len(forbidden) // 2).all())
            self.assertEqual(len(forbidden), len(train) // 3)

    def test_zero_strength_reproduces_plain_training(self):
        ids = speakers()
        ix = np.flatnonzero(ids == ids[0])
        x = torch.randn((len(ids), 6, 16), generator=torch.Generator().manual_seed(44))
        classification = x[ix, :5]
        ordinary = fit(classification, 347, 3, auxiliary=contrastive)
        for strength in (0.0, 0.1):
            adv = partial(RecordingHead, ix, 3, swapped=x, strength=strength)
            actual = fit(classification, 347, 3, auxiliary=contrastive, adversary=adv)
            self.assertEqual(set(ordinary), set(actual))
            if strength == 0.0:
                for k in actual:
                    np.testing.assert_array_equal(ordinary[k], actual[k])
            else:
                self.assertFalse(np.allclose(ordinary["weight"], actual["weight"]))

    def test_adversary_does_not_read_test_tv(self):
        ids = speakers()
        ix = np.flatnonzero(ids == ids[0])
        x = torch.zeros(len(ids), 6, 2)
        for fold in range(4):
            x.zero_()
            x[:, fold + 2] = 80
            head = RecordingHead(
                ix, fold, torch.zeros(2), torch.ones(2), swapped=x, strength=0.1
            )
            self.assertEqual(head.x.shape, (len(ix), 5, 2))
            self.assertFalse(head.x.any())

    def test_new_sources_unseen_in_previous_splits(self):
        prior = table("sources")
        for split in ("confirm", "second", "reserve", "paired", "cues"):
            prior += table(split + "/sources")
        fresh = table("adversarial/sources")
        self.assertEqual(len(fresh), 44)
        for k, n in (("source", 44), ("sha256", 44), ("utterance", 22)):
            ids = {r[k] for r in fresh}
            self.assertEqual(len(ids), n)
            self.assertTrue(ids.isdisjoint(r[k] for r in prior))
        for sound in ("Gunshot", "Screaming"):
            self.assertEqual(
                len({r["speaker"] for r in fresh if r["label"] == sound}), 22
            )
        self.assertTrue(
            {r["speaker"] for r in fresh}.isdisjoint(
                r["speaker"] for r in table("sources")
            )
        )
        self.assertTrue(
            {r["sha256"] for r in table("adversarial/rooms")}.isdisjoint(
                r["sha256"] for r in table("rooms")
            )
        )
        self.assertCountEqual(comparison_pairs("adversarial").ravel(), range(44))
