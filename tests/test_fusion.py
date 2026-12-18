"""Fusion tests that run with just the public assignment tables."""
import unittest
from collections import Counter

import numpy as np

from room_or_screen.audio import table
from room_or_screen.fusion_eval import FOLDS, combined_scores, shared_cutoff
from room_or_screen.fusion_train import LAYERS


class Fusion(unittest.TestCase):
    def test_confirm_is_new_and_balanced(self):
        prior = table("sources")
        source = table("confirm/sources")
        rooms = table("confirm/rooms")
        self.assertEqual(len(source), 384)
        self.assertEqual(len(rooms), 32)
        for k in ("sha256", "source", "speaker", "utterance"):
            self.assertTrue({r[k] for r in prior}.isdisjoint(r[k] for r in source))
        for k in ("id", "sha256"):
            self.assertTrue(
                {r[k] for r in table("rooms")}.isdisjoint(r[k] for r in rooms)
            )
        self.assertEqual(len({r["sha256"] for r in source}), 384)
        self.assertEqual(len({r["source"] for r in source}), 384)
        self.assertEqual(len({r["utterance"] for r in source}), 192)
        assignments = table("confirm/test")
        location = {r["source"]: r["room"] for r in assignments}
        self.assertEqual(len(assignments), len(location))
        self.assertEqual(set(location), {r["source"] for r in source})
        self.assertEqual(set(location.values()), {r["id"] for r in rooms})
        for sound in ("Gunshot", "Screaming"):
            group = [r for r in source if r["label"] == sound]
            for counter in (
                Counter(r["speaker"] for r in group),
                Counter(location[r["source"]] for r in group),
            ):
                self.assertEqual(len(counter), 32)
                self.assertEqual(set(counter.values()), {6})

    def test_followup_is_disjoint(self):
        seen = table("sources") + table("confirm/sources")
        new = table("second/sources")
        self.assertEqual(len(new), 256)
        self.assertEqual(len({r["source"] for r in new}), 256)
        self.assertEqual(len({r["speaker"] for r in new}), 8)
        for k in ("sha256", "source", "speaker", "utterance"):
            self.assertTrue({r[k] for r in new}.isdisjoint(r[k] for r in seen))
        earlier = table("rooms") + table("confirm/rooms")
        rooms = table("second/rooms")
        self.assertEqual(len(rooms), 8)
        self.assertTrue(
            {r["sha256"] for r in rooms}.isdisjoint(r["sha256"] for r in earlier)
        )
        locations = {r["source"]: r["room"] for r in table("second/test")}
        self.assertEqual(set(locations.values()), {r["id"] for r in rooms})
        for event in ("Gunshot", "Screaming"):
            selected = [r for r in new if r["label"] == event]
            self.assertEqual(len(selected), 128)
            self.assertEqual(
                set(Counter(locations[r["source"]] for r in selected).values()), {16}
            )
            self.assertEqual(
                set(Counter(r["speaker"] for r in selected).values()), {16}
            )

    def test_shared_cutoff_respects_both_sounds(self):
        before = np.array([[5.0, -1.0, 1.0, 2.0], [6.0, 1.0, 2.0, -1.0]])
        after = np.array([[-10.0, 8.0, 6.0, 3.0], [10.0, -1.0, 0.0, 1.0]])
        labels = np.array(["Gunshot", "Screaming"])
        t = shared_cutoff(before, after, labels, 0)
        self.assertAlmostEqual(t, -0.5)
        self.assertTrue(np.all((after[:, 1:] > t).sum(1) >= (before[:, 1:] > 0).sum(1)))

    def test_shared_cutoff_keeps_tied_replays(self):
        labels = np.array(["Gunshot", "Screaming"])
        old = np.array([[0.0, 1.0, -1.0], [0.0, 1.0, -1.0]])
        tied = np.array([[0.0, 0.1, 0.1], [0.0, 0.2, 0.2]])
        t = shared_cutoff(old, tied, labels, 0)
        self.assertEqual((tied[:, 1:] > t).sum(), 4)

    def test_joint_fold_and_layer_order(self):
        rng = np.random.default_rng(394)
        x = rng.normal(size=(7, 2, 34, 2048)).astype("f4")
        model = rng.normal(size=(4, 6145))
        ref, tv = combined_scores(x, model)
        stack = np.concatenate([x[i - 1] for i in LAYERS], axis=-1)
        for j, fold in enumerate(FOLDS):
            w = model[fold]
            np.testing.assert_allclose(ref[j], stack[:, 0] @ w[:-1] + w[-1])
            np.testing.assert_allclose(tv[j], stack[:, 1 + j] @ w[:-1] + w[-1])
