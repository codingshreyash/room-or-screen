"""Offline checks for the external recordings and both audio adapters."""
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.special import softmax

from room_or_screen.audio import LENGTH
from room_or_screen.audio_decision import coefficients
from room_or_screen.audio_projection import features, initialize
from room_or_screen.external_audio import member, mix, simulations, window
from room_or_screen.external_eval import aggregate, read_manifest


class ExternalRecordings(unittest.TestCase):
    def test_range_contains_exact_member(self):
        f = io.BytesIO()
        with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("folder/file.wav", b"hello")
            z.writestr("folder/other.wav", b"world")
            end = z.getinfo("folder/other.wav").header_offset
        data = f.getvalue()[:end]
        self.assertEqual(member(data, "file.wav"), b"hello")
        with self.assertRaises(ValueError):
            member(data, "other.wav")

    def test_short_stereo_recording_and_silence(self):
        x = np.zeros((8000, 2))
        x[4000] = 0.9

        def clip(x):
            buf = io.BytesIO()
            sf.write(buf, x, 8000, format="WAV")
            buf.seek(0)
            return window(buf)

        y = clip(x)
        self.assertEqual(y.shape, (LENGTH,))
        self.assertEqual(y.argmax(), LENGTH // 2)
        with self.assertRaises(ValueError):
            clip(0 * x)

    def test_identity_filter_and_common_level(self):
        rng = np.random.default_rng(35)
        x = rng.normal(size=LENGTH).astype("f4")
        impulse = np.zeros(1025)
        impulse[512] = 1
        a, b = simulations(x, [impulse])
        y = mix(rng.normal(size=LENGTH) * 12, [a, b])
        self.assertLessEqual(abs(y).max(), 0.990001)
        np.testing.assert_allclose(y[0], y[1], atol=1e-6)

    def test_device_selection(self):
        rng = np.random.default_rng(229)
        scores = rng.normal(size=(2, 4, 7, 5))
        folds = np.array([3, 1, 1, 2, 0])
        combined = aggregate(scores)
        np.testing.assert_allclose(combined, scores.sum(1) / 4)
        selected = aggregate(scores, folds)
        self.assertEqual(selected.shape, (2, 7, 5))
        for i, f in enumerate(folds):
            np.testing.assert_array_equal(selected[:, :, i], scores[:, f, :, i])

    def test_requires_documented_different_recordings(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "pairs.csv"
            header = "pair,event,direct,replay,brand,model,provenance\n"
            ok = "a,Gunshot,x.wav,y.wav,ACME,T23,recording notes\n"
            for row in [
                "",
                ok + ok,
                ok.replace("recording notes", ""),
                ok.replace("y.wav", "x.wav"),
                ok.replace("T23", "AVS-325KS"),
            ]:
                p.write_text(header + row)
                with self.assertRaises(ValueError):
                    read_manifest(p)
            p.write_text(header + ok)
            self.assertEqual(len(read_manifest(p)), 1)


class AudioDecision(unittest.TestCase):
    def test_projection_applies_without_labels_and_is_batch_independent(self):
        rng = np.random.default_rng(529)
        x = rng.normal(size=(42, 31))
        h, mean, components, initial = initialize(
            x, np.arange(42) % 3, rng.normal(size=(3, 32)), dim=12
        )
        self.assertEqual(initial.shape, (13, 32))
        self.assertTrue(np.isfinite(initial).all())
        np.testing.assert_allclose(
            features(x[1:2], mean, components) @ initial, (h @ initial)[1:2], atol=1e-6
        )
        self.assertEqual(h[0, -1], 1)

    def test_mixture_is_continuous_and_independent(self):
        x = np.array([[0.2, 0.7, 0], [0.6, 0.04, 1]])
        p = coefficients(x, (np.eye(3), np.zeros(3)))
        np.testing.assert_allclose(p[0], softmax(x[0]))
        self.assertTrue((p > 0).all())
