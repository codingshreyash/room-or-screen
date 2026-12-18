"""Check event assignments, held-out brands and the saved network format."""
import unittest

import numpy as np
import torch

from room_or_screen.audio import table
from room_or_screen.nonlinear_eval import scores
from room_or_screen.nonlinear_train import columns, fit, network
from room_or_screen.nonlinear_verify import replay


class Nonlinear(unittest.TestCase):
    def test_reserve_uses_new_files_and_excerpts(self):
        earlier = table("confirm/sources") + table("second/sources")
        recent = table("reserve/sources")
        rooms = {r["source"]: r["room"] for r in table("reserve/test")}
        self.assertEqual(len(recent), 80)
        self.assertEqual(len(rooms), 80)
        self.assertEqual(set(rooms), {r["source"] for r in recent})
        for field in ("utterance", "source", "sha256"):
            values = {r[field] for r in recent}
            self.assertTrue(
                values.isdisjoint(r[field] for r in earlier + table("sources"))
            )
            self.assertEqual(len(values), 40 if field == "utterance" else 80)
        for event in ("Gunshot", "Screaming"):
            clips = [r for r in recent if r["label"] == event]
            self.assertEqual(len(clips), 40)
            self.assertEqual(
                {r["speaker"] for r in clips}, {r["speaker"] for r in earlier}
            )
            self.assertEqual(
                {rooms[r["source"]] for r in clips},
                {r["id"] for r in table("reserve/rooms")},
            )
        self.assertTrue(
            {r["speaker"] for r in recent}.isdisjoint(
                r["speaker"] for r in table("sources")
            )
        )
        self.assertTrue(
            {r["sha256"] for r in table("reserve/rooms")}.isdisjoint(
                r["sha256"] for r in table("rooms")
            )
        )

    def test_training_columns_exclude_test_brands(self):
        brands = {r["name"]: r["brand"] for r in table("profiles")}
        for fold in range(4):
            withheld = {r["brand"] for r in table("profiles") if int(r["fold"]) == fold}
            use = columns(fold)
            self.assertEqual(use[:2], [0, 1])
            self.assertEqual(len(set(use)), 5)
            for r in table("train"):
                self.assertTrue(
                    withheld.isdisjoint(brands[r[f"fold{i-2}"]] for i in use[2:])
                )

    def test_validation_has_no_effect_on_scale(self):
        x = torch.arange(6 * 5 * 4, dtype=torch.float32).reshape(6, 5, 4)
        params = fit(x, 347, 1)
        np.testing.assert_allclose(params["mean"], x.numpy().mean((0, 1)))
        np.testing.assert_allclose(params["scale"], x.numpy().std((0, 1)))
        self.assertEqual(sum(p.numel() for p in network(6144).parameters()), 196673)

    def test_fold_scores_match_pytorch(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(7, 3, 34, 2048)).astype("f4")
        dims = dict(
            mean=(6144,),
            scale=(6144,),
            weight=(32, 6144),
            bias=(32,),
            output=(1, 32),
            intercept=(1,),
        )
        p = {k: rng.normal(size=(4, *shape)).astype("f4") for k, shape in dims.items()}
        p["scale"] = np.abs(p["scale"]) + 0.1
        np.testing.assert_allclose(scores(x, p), replay(x, p), rtol=1e-8, atol=1e-8)
