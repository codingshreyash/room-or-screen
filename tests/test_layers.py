import unittest

import numpy as np

from room_or_screen.layer_calibration import threshold
from room_or_screen.layer_eval import PRIMARY, Predictions, choose, measure


class LayerComparison(unittest.TestCase):
    def test_cutoff_from_training_replay_count(self):
        scores = np.array([[3.0, -2.0], [1.0, 8.0]])
        for n in range(5):
            self.assertEqual((scores > threshold(scores, n)).sum(), n)
        with self.assertRaises(ValueError):
            threshold(scores, -1)

    def test_same_detection_uses_each_folds_cutoff(self):
        ref = np.array([[0.7, 0.1], [12.0, 9.0]])
        tv = np.array([[0.8, 0.6], [13.0, 11.0]])
        pred = Predictions(ref, tv, np.array([[0.5], [11.5]]))
        got = measure(pred, 3, 3)
        self.assertAlmostEqual(got["detection"], 0.75)
        self.assertEqual(got["fp_at_same7"], 0.50)
        self.assertEqual(got["fp_at_clean7"], 0.50)
        # Shift one fold's score scale and cutoff by the same constant.
        shifted = Predictions(
            ref - [[0], [10]], tv - [[0], [10]], np.array([[0.5], [1.5]])
        )
        self.assertEqual(measure(shifted, 3, 3)["fp_at_same7"], 0.50)

    def test_selection_ignores_check_and_late_layers(self):
        rows = []
        for channel, kind in PRIMARY.items():
            for split in ("test", "check"):
                for layer in range(1, 25):
                    rows.append(
                        dict(
                            split=split,
                            channel=channel,
                            training=kind,
                            layer=layer,
                            event="Gunshot",
                            fp_at_clean7=1 - layer / 24 if split == "test" else 0,
                            fp_at_same7=0.5 if split == "test" else 0,
                        )
                    )
        self.assertEqual([p["layer"] for p in choose(rows)], [6, 1])

    def test_cluster_resampling_preserves_paired_indicators(self):
        # If all replays score above every reference, any resample of
        # speakers and brands must still have zero false alarms.
        from room_or_screen.layer_comparison import matched_difference
        from room_or_screen.layer_eval import FOLDS
        from threadpoolctl import threadpool_limits

        shape = (len(FOLDS), 4)
        perfect = Predictions(
            -np.ones(shape), np.ones(shape), np.zeros((len(FOLDS), 1))
        )
        with threadpool_limits(limits=1):
            result = matched_difference(perfect, perfect, ["a", "a", "b", "c"])
        np.testing.assert_allclose(result, [0, 0, 0])
