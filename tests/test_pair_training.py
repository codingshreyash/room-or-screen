"""Offline tests for individual supervision and the independent recording set."""
import unittest
from collections import Counter, defaultdict
from itertools import permutations
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from room_or_screen.audio import table
from room_or_screen.audio_decision import CHOICE_QUESTION, CLASSES
from room_or_screen.audio_projection import QUESTION
from room_or_screen.diverse_connector import CHOICES, DESCRIPTIONS, YES_NO
from room_or_screen.diverse_inputs import LABELS
from room_or_screen.pair_train import schedule, signature, write
from room_or_screen.pair_inputs import validate
from room_or_screen.pair_eval import summarize, evidence


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y = np.repeat(np.arange(11), [1080] * 3 + [400] * 8)
        # The training pool contains two views per event and one per speech control.
        cls.sources = np.arange(len(cls.y)) // 2
        speech = cls.y == 2
        cls.sources[speech] = np.arange(1080) + 10000
        cls.batches = schedule(cls.y, cls.sources)

    def test_once_per_source(self):
        self.assertEqual(self.batches, schedule(self.y, self.sources))
        indices = [i for _, ids, _ in self.batches for i in ids]
        self.assertEqual(len(indices), 2056)
        self.assertEqual(len(set(self.sources[indices])), 2056)
        self.assertEqual(np.bincount(self.y[indices]).tolist(), [536] * 3 + [56] * 8)

    def test_targets_follow_actual_option_order(self):
        by_prompt = defaultdict(set)
        binary = {
            pattern.format(word): k
            for k, word in enumerate(DESCRIPTIONS)
            for pattern in YES_NO
        }
        counts = Counter()
        for task, ids, answers in self.batches:
            self.assertTrue(task.individual)
            counts[task.text] += 1
            if task.binary:
                requested = binary[task.text]
                self.assertEqual(sorted(answers), [0, 0, 1, 1])
                self.assertEqual(
                    [int(self.y[i] == requested) for i in ids], list(answers)
                )
                by_prompt[task.text].update(self.y[ids][np.array(answers) == 0])
            else:
                self.assertEqual(sorted(answers), [0, 1, 2])
                self.assertEqual(
                    [task.classes[t] for t in answers], self.y[ids].tolist()
                )
                by_prompt[task.text].add(task.classes)
        self.assertEqual(
            counts, Counter({q: 80 for q in CHOICES} | {q: 7 for q in binary})
        )
        self.assertFalse({QUESTION, CHOICE_QUESTION} & set(counts))
        for q in CHOICES:
            self.assertEqual(by_prompt[q], set(permutations(range(3))))
        for q, k in binary.items():
            self.assertEqual(by_prompt[q], set(range(len(LABELS))) - {k})

    def test_checkpoint_belongs_to_inputs_and_schedule(self):
        a, w = np.eye(3), np.ones((3, 4))
        batches = self.batches[:5]
        token = signature(a, w, batches)
        for other in [(a * 2, w, batches), (a, w * 2, batches), (a, w, batches[::-1])]:
            self.assertNotEqual(token, signature(*other))
        with TemporaryDirectory() as d:
            p = Path(d) / "resume.npz"
            write(p, weights=w, run_id=token)
            write(p, weights=w * 2, run_id=token)
            with np.load(p) as saved:
                self.assertEqual(str(saved["run_id"]), token)
                np.testing.assert_equal(saved["weights"], w * 2)


class HeldOut(unittest.TestCase):
    def test_weight_check_uses_all_eleven_descriptions(self):
        x = np.zeros((3, 587))
        x[0, 0] = 1
        x[1, [1, 3]] = [0.9, 0.1]
        x[2, [2, 10]] = [0.1, 0.9]
        x[:, 12] = 3
        self.assertEqual(
            evidence("sample", x, np.arange(3)),
            dict(split="sample", n=3, top_match=2, target_above_95=1),
        )

    def test_matched_conditions_and_disjoint_ids(self):
        rows = table("pairs")
        validate(rows)
        for key, value in [
            ("overlap", "Laughter"),
            ("source", rows[3]["source"]),
            ("sha256", table("diverse")[0]["sha256"]),
            ("crop", rows[1]["crop"]),
            ("utterance", rows[1]["utterance"]),
        ]:
            changed = [{**rows[0], key: value}, *rows[1:]]
            with self.assertRaises(AssertionError):
                validate(changed)

    def test_held_out_counts_and_paired_directions(self):
        rows = table("pairs")
        truth = np.r_[
            np.repeat([0, 1, 2], [61, 51, 51]),
            np.repeat([0, 1, 2], 60),
            [CLASSES.index(r["label"]) for r in rows],
        ]
        pred = {k: truth.copy() for k in ("linear", "start", "trained")}
        for k in ("start_yes", "trained_yes"):
            pred[k] = (truth == 1).astype(int)
        pred["linear"][0] = 1
        pred["trained"][1:3] = 1
        pred["trained_yes"][343:345] = [1, 0]
        pred["trained"][343] = 1
        clips, rates, changes, binary = summarize(truth, pred, rows)
        self.assertEqual(len(clips), 451)
        self.assertEqual(clips[163]["trained_yes"], "")
        self.assertEqual((changes[0]["gains"], changes[0]["losses"]), (1, 2))
        self.assertEqual((binary[-1]["hits"], binary[-1]["false_alarms"]), (35, 1))
        groups = {
            r["group"]: (r["correct"], r["n"])
            for r in rates
            if r["split"] == "matched" and r["method"] == "trained"
        }
        self.assertEqual(
            groups, dict(all=(107, 108), single=(35, 36), multiple=(36, 36))
        )
