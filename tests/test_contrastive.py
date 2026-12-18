"""Verify the matched data, contrastive targets and single-clip inference."""
import unittest
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from room_or_screen.audio import table
from room_or_screen.contrastive_eval import ordering
from room_or_screen.contrastive_train import contrastive, ranking
from room_or_screen.nonlinear_train import network


class MatchedTraining(unittest.TestCase):
    def test_held_out_events_and_excerpts(self):
        prior = table("sources")
        for split in ("confirm", "second", "reserve"):
            prior.extend(table(f"{split}/sources"))
        new = table("paired/sources")
        self.assertEqual(len(new), 240)
        for key, count in (("source", 240), ("sha256", 240), ("utterance", 120)):
            ids = {r[key] for r in new}
            self.assertEqual(len(ids), count)
            self.assertTrue(ids.isdisjoint(r[key] for r in prior))
        rooms = {r["source"]: r["room"] for r in table("paired/test")}
        self.assertEqual(len(rooms), 240)
        self.assertEqual(set(rooms), {r["source"] for r in new})
        speakers = {r["speaker"] for r in new}
        self.assertTrue(speakers.isdisjoint(r["speaker"] for r in table("sources")))
        self.assertTrue(
            {r["sha256"] for r in table("paired/rooms")}.isdisjoint(
                r["sha256"] for r in table("rooms")
            )
        )
        for sound in ("Gunshot", "Screaming"):
            selected = [r for r in new if r["label"] == sound]
            for counts in (
                Counter(r["speaker"] for r in selected),
                Counter(rooms[r["source"]] for r in selected),
            ):
                self.assertEqual(len(counts), 40)
                self.assertEqual(set(counts.values()), {3})

    def test_contrast_is_within_each_group_and_excludes_self(self):
        g = torch.Generator().manual_seed(2)
        x = torch.rand(3, 5, 32, generator=g, requires_grad=True)
        expected = []
        for group in F.normalize(x, dim=-1):
            ref, *tv = group
            for i, a in enumerate(tv):
                for j, b in enumerate(tv):
                    if i != j:
                        expected.append(F.softplus((a @ ref - a @ b) / 0.1))
        loss = contrastive(x, None)
        torch.testing.assert_close(loss, torch.stack(expected).mean())
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue((x.grad.norm(dim=-1) > 0).all())

    def test_matching_reference_matters(self):
        a, b = torch.eye(2)
        aligned = torch.stack(
            [torch.stack([ref, tv, tv, tv, tv]) for ref, tv in ((a, b), (b, a))]
        )
        shuffled = aligned.clone()
        shuffled[:, 0] = aligned.flip(0)[:, 0]
        self.assertLess(contrastive(aligned, None), contrastive(shuffled, None))
        y = torch.tensor([[-1.0, 1.0, 1.0, 1.0, 1.0]])
        self.assertLess(ranking(None, y), ranking(None, -y))
        torch.testing.assert_close(ranking(None, y), ranking(None, y + 4))

    def test_reference_is_unavailable_at_inference(self):
        model = network(20).eval()
        x = torch.randn(5, 20)
        with torch.inference_mode():
            batch = model(x)
            torch.testing.assert_close(batch[1:], model(x[1:]))
            torch.testing.assert_close(batch[0], model(x[0]))

    def test_pair_order_is_separate_from_detection(self):
        ref = np.array([[-2.0, -3.0, -1.0]])
        tv = np.array([[-1.0, -3.0, -2.0]])
        self.assertEqual(ordering(ref, tv), 0.5)
        self.assertEqual((tv > 0).mean(), 0.0)
