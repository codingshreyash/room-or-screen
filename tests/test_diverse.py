"""Offline checks for training prompts, speaker separation and scoring."""
from collections import Counter
import unittest
from unittest.mock import patch

import numpy as np

from room_or_screen.audio import table
from room_or_screen.audio_decision import CHOICE_QUESTION
from room_or_screen.audio_projection import QUESTION
from room_or_screen.diverse_connector import WORDS, tasks
from room_or_screen.diverse_eval import paired
from room_or_screen.diverse_inputs import LABELS, jobs, summaries, verify
from room_or_screen.temporal_inputs import moments


class DiverseInputs(unittest.TestCase):
    def test_unique_sources_even_across_partitions(self):
        rows = table("diverse")
        verify(rows)
        for field in ("source", "path", "sha256"):
            duplicate = [{**rows[0], field: rows[-1][field]}, *rows[1:]]
            with self.assertRaises(ValueError):
                verify(duplicate)

    def test_training_views_have_different_speech_and_share_the_event(self):
        rows = table("diverse")
        voices = list(map(str, range(3704)))
        pairs = jobs(rows, "train", voices, ["r1", "r2"])
        self.assertEqual(pairs, jobs(rows, "train", voices[::-1], ["r1", "r2"]))
        self.assertEqual(len(pairs), 6440)
        for a, b in zip(pairs[:5360:2], pairs[1:5360:2], strict=True):
            self.assertEqual(a[0], b[0])
            self.assertEqual(a[0]["split"], "train")
            self.assertNotEqual(a[1], b[1])
            self.assertIsNone(a[2])
            self.assertIn(b[2], ("r1", "r2"))
        self.assertTrue(all(row[0] is None for row in pairs[5360:]))

    def test_new_evaluation_has_no_repeated_video(self):
        items = jobs(table("diverse"), "eval", list(map(str, range(532))), ["r1"])
        self.assertEqual(len(items), 180)
        self.assertEqual(len({row["source"] for row, *_ in items if row}), 120)
        self.assertTrue(all(room is None for _, _, room, _ in items))

    def test_original_feature_block_and_no_cross_clip_normalization(self):
        x = np.random.default_rng(4).normal(size=(3, 26, 3072)).astype("f4")
        both = summaries(x)
        np.testing.assert_array_equal(both[:, :6144], moments(x).reshape(3, -1))
        np.testing.assert_array_equal(both[:1], summaries(x[:1]))


class PromptSchedule(unittest.TestCase):
    def test_all_prompts_exclude_benchmark_and_keep_correct_answer_order(self):
        plan = tasks()
        self.assertEqual(len(plan), 40)
        self.assertEqual(len({t.text for t in plan}), 28)
        self.assertFalse({QUESTION, CHOICE_QUESTION}.intersection(t.text for t in plan))
        self.assertEqual(len({t.classes for t in plan if not t.binary}), 6)
        self.assertEqual(len(WORDS), len(LABELS))
        rng = np.random.default_rng(579)
        y = np.tile(np.arange(len(LABELS)), 9)
        for i, t in enumerate(plan):
            batch = list(t.batches(y, rng))
            self.assertEqual(len(batch), 2 if t.binary else 3)
            for k, indices in zip(t.classes, batch, strict=True):
                self.assertTrue((y[indices] == k).all())
                self.assertEqual(len(indices), 9 if i < 28 else 1)
            with patch(
                "room_or_screen.diverse_connector.reader", return_value=("f", None)
            ) as call:
                self.assertEqual(t.reader("m"), "f")
                if t.binary:
                    call.assert_called_once_with("m", question=t.text)
                else:
                    call.assert_called_once_with("m", t.classes, choice_question=t.text)
        binary = [t for t in plan[:28] if t.binary]
        for position in (0, 1):
            self.assertEqual(
                Counter(t.classes[position] for t in binary),
                Counter({k: 2 for k in range(11)}),
            )

    def test_mean_of_projections_equals_projection_of_mean(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(40, 15))
        w = rng.normal(size=(15, 12))
        np.testing.assert_allclose(x.mean(0) @ w, (x @ w).mean(0), atol=1e-10)

    def test_disagreements_use_correctness(self):
        truth = np.array([0, 1, 2, 1, 1])
        control = np.array([0, 0, 1, 2, 0])
        current = np.array([1, 1, 2, 0, 0])
        result = paired(current, control, truth)
        self.assertEqual((result["gains"], result["losses"]), (2, 1))
        self.assertEqual(result["delta"], 0.2)
        self.assertEqual(paired(current, current, truth)["sign_p"], 1)
