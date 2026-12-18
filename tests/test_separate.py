"""Check sound routing, gradient scales and the pooled evaluation split."""
import unittest

import numpy as np
import torch

from room_or_screen.adversarial_train import RecordingHead
from room_or_screen.audio import table
from room_or_screen.fusion_eval import SOUNDS, records, training_labels
from room_or_screen.layer_eval import Predictions
from room_or_screen.nonlinear_train import network
from room_or_screen.separate_eval import SETS, combine
from room_or_screen.separate_train import SeparateHeads


class Separate(unittest.TestCase):
    def setUp(self):
        # Use every recording for one training speaker, including all swaps.
        sources = {r["source"]: r["speaker"] for r in table("sources")}
        speakers = [sources[r["source"]] for r in table("train")]
        self.ix = np.flatnonzero(np.array(speakers) == speakers[0])
        self.labels = training_labels()[self.ix]
        self.x = torch.randn(
            (len(speakers), 6, 16), generator=torch.Generator().manual_seed(55)
        )

    def gradient(self, strengths):
        torch.manual_seed(82)
        net = network(16)
        args = self.ix, 3, torch.zeros(16), torch.ones(16)
        if isinstance(strengths, float):
            head = RecordingHead(*args, swapped=self.x, strength=strengths)
        else:
            head = SeparateHeads(*args, swapped=self.x, strengths=strengths)
        hidden = net[:2](self.x[self.ix, :5])
        loss = head(net, hidden, torch.arange(len(self.ix)), 4)
        return torch.autograd.grad(loss, hidden)[0]

    def test_equal_penalties_match_the_masked_head(self):
        torch.testing.assert_close(
            self.gradient((0.1, 0.1)), self.gradient(0.1), atol=1e-7, rtol=1e-5
        )

    def test_each_head_only_penalizes_its_sound(self):
        g = self.gradient((0.5, 0.0))
        s = self.gradient((0.0, 0.1))
        for grad, sound in zip((g, s), SOUNDS, strict=True):
            self.assertGreater(grad[self.labels == sound].abs().sum().item(), 0)
            self.assertEqual(grad[self.labels != sound].count_nonzero().item(), 0)
        torch.testing.assert_close(g + s, self.gradient((0.5, 0.1)))
        torch.testing.assert_close(g, 5 * self.gradient((0.1, 0.0)))

    def test_held_out_brands_never_reach_either_head(self):
        for fold in range(4):
            x = torch.zeros_like(self.x)
            x[:, fold + 2] = 1
            heads = SeparateHeads(
                self.ix,
                fold,
                torch.zeros(16),
                torch.ones(16),
                swapped=x,
                strengths=(0.5, 0.1),
            )
            self.assertFalse(heads.x.any())
            for sound, (local, _, _, _) in heads.heads.items():
                both = local[heads.pairs] >= 0
                np.testing.assert_array_equal(both.all(dim=1), self.labels == sound)
                self.assertTrue(both[:, 0].equal(both[:, 1]))

    def test_pooled_evaluation_has_disjoint_recordings(self):
        training = [r for r in table("sources") if r["split"] == "train"]
        rows = [r for split in SETS for r in records(split)]
        self.assertEqual(len(rows), 1404)
        for field in ("source", "sha256", "speaker"):
            seen = {r[field] for r in rows}
            self.assertTrue(seen.isdisjoint(r[field] for r in training))
            self.assertEqual(len(seen), 56 if field == "speaker" else len(rows))

    def test_pool_weights_clips_equally_and_keeps_training_cutoffs(self):
        a = Predictions(np.array([[3.0]]), np.array([[4.0]]), np.array([[2.0]]))
        b = Predictions(np.ones((1, 3)), np.full((1, 3), 2.0), a.cutoff)
        fp, tp = combine([a, b]).decisions()
        self.assertEqual(fp.mean(), 0.25)
        self.assertEqual(tp.mean(), 0.25)
        b.cutoff = a.cutoff + 1
        with self.assertRaises(AssertionError):
            combine([a, b])
