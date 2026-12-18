"""Checks that can run before the model or audio downloads."""
import unittest
from collections import Counter, defaultdict

import numpy as np
from scipy.signal import correlate

from room_or_screen.audio import ANCHOR, table
from room_or_screen.channels import TEST, TRAIN, channel
from room_or_screen.evaluate import PROFILES, rank, scores
from room_or_screen.followup import matched
from room_or_screen.train import assign_paths, cutoffs


class Splits(unittest.TestCase):
    def test_recordings_and_speakers(self):
        rows = table("sources")
        self.assertEqual(
            Counter(r["split"] for r in rows),
            dict(train=120, test=80, fresh=60, check=320),
        )
        for key in ("source", "sha256"):
            self.assertEqual(len({r[key] for r in rows}), 580)
        for key in ("speaker", "utterance"):
            train = {r[key] for r in rows if r["split"] == "train"}
            test = {r[key] for r in rows if r["split"] != "train"}
            self.assertTrue(train.isdisjoint(test))
        original = {r["utterance"] for r in rows if r["split"] == "test"}
        self.assertFalse(
            any(r["utterance"] in original for r in rows if r["split"] == "fresh")
        )
        checked = {r["utterance"] for r in rows if r["split"] == "check"}
        self.assertEqual(len(checked), 160)
        self.assertTrue(
            checked.isdisjoint(r["utterance"] for r in rows if r["split"] != "check")
        )
        expected = {r["source"] for r in rows if r["split"] != "train"}
        self.assertEqual(Counter(r["source"] for r in table("test")), Counter(expected))

    def test_rooms_and_codecs(self):
        groups = table("train")
        sources = {s["source"]: s for s in table("sources")}
        train = {r["room"] for r in groups}
        test = {r["room"] for r in table("test")}
        self.assertTrue(train.isdisjoint(test))
        self.assertEqual((len(train), len(test)), (90, 62))
        check_rooms = {r["id"] for r in table("rooms") if r["split"] == "check"}
        self.assertEqual(len(check_rooms), 32)
        for row in table("test"):
            self.assertEqual(
                row["room"] in check_rooms, sources[row["source"]]["split"] == "check"
            )
        self.assertNotIn("amr", TRAIN)
        choices = assign_paths(groups, sources)
        self.assertEqual(Counter(choices), {k: 90 for k in range(4)})
        for key, row in sources.items():
            selected = [i for i, g in enumerate(groups) if g["source"] == key]
            count = 3 if row["split"] == "train" else 0
            self.assertEqual(len({groups[i]["room"] for i in selected}), count)
            self.assertEqual(len(set(choices[selected])), count)

    def test_whole_brands_held_out(self):
        self.assertEqual(len(PROFILES), 33)
        folds = defaultdict(set)
        for p in PROFILES:
            folds[p["brand"]].add(p["fold"])
        self.assertEqual(len(folds), 19)
        self.assertTrue(all(len(v) == 1 for v in folds.values()))
        expected = {p["name"]: p["fold"] for p in PROFILES}
        self.assertNotIn(ANCHOR, expected)
        for row in table("train"):
            for i in range(4):
                self.assertEqual(expected[row[f"fold{i}"]], str(i))


class Codecs(unittest.TestCase):
    def test_duration_and_alignment(self):
        x = np.random.default_rng(215).normal(0, 0.05, 32000).astype("f4")
        band = channel(x, "band")
        self.assertFalse(np.array_equal(x, band))
        for mode in (m for m in TEST if m != "band"):
            with self.subTest(mode=mode):
                ref = band if mode in ("mulaw", "amr") else x
                y = channel(x, mode)
                self.assertEqual(y.shape, x.shape)
                self.assertTrue(np.isfinite(y).all())
                self.assertFalse(np.array_equal(y, ref))
                self.assertGreater(y.std(), 0.001)
                lag = np.argmax(correlate(y, ref)) - len(ref) + 1
                self.assertLessEqual(abs(lag), 2)
                np.testing.assert_array_equal(y, channel(x, mode))

    def test_wrong_length(self):
        with self.assertRaises(ValueError):
            channel(np.zeros(31999), "amr")


class Scoring(unittest.TestCase):
    def test_profile_and_fold_order(self):
        x = np.arange(2 * 34).reshape(2, 34, 1)
        models = np.array([[1, 100 * f] for f in range(4)])
        ref, tv = scores(x, {"models": models})
        for i, profile in enumerate(PROFILES):
            bias = 100 * int(profile["fold"])
            np.testing.assert_array_equal(ref[i], [bias, bias + 34])
            np.testing.assert_array_equal(tv[i], ref[i] + 1 + i)

    def test_ties_and_equal_detection(self):
        ref = np.array([[0, 2]])
        tv = np.array([[2, 3]])
        self.assertEqual(rank(ref, tv)[0], 0.875)
        self.assertEqual(matched(ref, tv, 1), 0)
        self.assertEqual(matched(ref, tv, 2), 0.5)
        with self.assertRaises(ValueError):
            matched(ref, tv, 0)

    def test_training_cutoffs(self):
        values = np.c_[np.arange(11), np.arange(10, 21)]
        np.testing.assert_array_equal(cutoffs(values), [0, 9, 12])
