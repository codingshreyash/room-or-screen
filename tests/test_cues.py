"""Check swap assignments, projections and hidden-feature matching."""
import unittest
from itertools import batched

import numpy as np
import torch

from room_or_screen.audio import table
from room_or_screen.cue_diagnostic import edges, retrieval
from room_or_screen.cue_inputs import CONTROLS, conditions, train_swaps
from room_or_screen.cue_train import Projection, basis


class RecordingCues(unittest.TestCase):
    def test_independent_recordings(self):
        old = table("sources")
        for name in ("confirm", "second", "reserve", "paired"):
            old.extend(table(name + "/sources"))
        new = table("cues/sources")
        self.assertEqual(len(new), 80)
        for key, n in (("source", 80), ("sha256", 80), ("utterance", 40)):
            values = {r[key] for r in new}
            self.assertEqual(len(values), n)
            self.assertTrue(values.isdisjoint(r[key] for r in old))
        self.assertTrue(
            {r["speaker"] for r in new}.isdisjoint(
                r["speaker"] for r in table("sources")
            )
        )
        self.assertTrue(
            {r["sha256"] for r in table("cues/rooms")}.isdisjoint(
                r["sha256"] for r in table("rooms")
            )
        )

    def test_training_swap_stays_within_speaker_and_event_class(self):
        src = {r["source"]: r for r in table("sources") if r["split"] == "train"}
        for a, b in zip(table("train"), train_swaps(), strict=True):
            other = b.pop("background")
            self.assertEqual(a, b)
            self.assertNotEqual(other, a["source"])
            for key in ("speaker", "label"):
                self.assertEqual(src[other][key], src[a["source"]][key])

    def test_controls_change_only_selected_variables(self):
        for name in CONTROLS:
            src = {r["source"]: r for r in table(name + "/sources")}
            observed = []
            for block in batched(conditions(name), 8):
                triples = [
                    (
                        r.get("background", r["source"]),
                        r.get("voice", r["source"]),
                        r["room"],
                    )
                    for r in block
                ]
                self.assertEqual(len(set(triples)), 8)
                self.assertEqual(len({src[e]["label"] for e, _, _ in triples}), 1)
                self.assertEqual(len({src[v]["speaker"] for _, v, _ in triples}), 2)
                observed.extend([triples[0][0], triples[4][0]])
                for mask in (1, 2, 3, 4):
                    for a, b in edges(mask):
                        changes = [
                            x != y for x, y in zip(triples[a], triples[b], strict=True)
                        ]
                        self.assertEqual(changes, [bool(mask & k) for k in (4, 2, 1)])
            self.assertCountEqual(observed, src.keys())

    def test_projection_uses_only_training_indices(self):
        d = torch.diag(torch.tensor([3.0, 2.0, 99.0]))
        remove = Projection(d, 1)(np.array([0, 1]), torch.ones(3))
        torch.testing.assert_close(
            remove(d), torch.diag(torch.tensor([0.0, 2.0, 99.0]))
        )
        full = Projection(d, None)(np.array([0, 1]), torch.ones(3))
        torch.testing.assert_close(full(d), torch.diag(torch.tensor([0.0, 0.0, 99.0])))
        self.assertEqual(basis(torch.ones(4, 3), None).shape, (3, 1))

    def test_projection_equals_projecting_weights(self):
        gen = torch.Generator().manual_seed(10)
        d = torch.randn((7, 32), generator=gen)
        op = Projection(d, 4)(np.arange(7), torch.ones(32))
        w = torch.randn((4, 32), generator=gen)
        torch.testing.assert_close(op(d) @ w.T, d @ op(w).T, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(op(op(d)), op(d))

    def test_retrieval_counts_ties_fractionally(self):
        x = np.ones((10, 8, 10))
        self.assertAlmostEqual(retrieval(x), 0.1)
        self.assertEqual(
            retrieval(np.broadcast_to(np.eye(10)[:, None, :], x.shape)), 1.0
        )
