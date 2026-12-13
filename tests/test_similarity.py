"""Offline tests using the generated demo. No recordings or network calls."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from similarity import embedding, score

ROOT = Path(__file__).resolve().parents[1]


class SimilarityTest(unittest.TestCase):
    def test_cosine(self):
        self.assertAlmostEqual(score([3, 4], [6, 8]), 1)
        self.assertAlmostEqual(score([3, 4], [-3, -4]), -1)
        self.assertAlmostEqual(score([1, 0], [0, -8]), 0)
        for left, right in (([], []), ([1], [0]), ([1], [1, 0]), ([1], [float("nan")])):
            with self.assertRaises(ValueError):
                score(left, right)

    def test_reject_empty_or_invalid_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "静音.wav"
            for wave in (np.zeros(32000), np.ones(400), np.full(32000, np.nan)):
                sf.write(path, wave, 16000, subtype="FLOAT")
                with self.assertRaises(ValueError):
                    embedding(path)

    def test_camplus(self):
        reference, rate = sf.read(ROOT / "demo/vocals.wav", frames=44100 * 9, always_2d=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "本机测试.wav"
            sf.write(path, reference, rate, subtype="FLOAT")
            original = embedding(path)
            self.assertEqual(len(original), 192)
            self.assertAlmostEqual(math.hypot(*original), 1, places=7)
            self.assertAlmostEqual(score(original, original), 1, places=7)
            mono = reference.mean(axis=1)
            sf.write(path, resample_poly(mono * 0.22, 400, 441), 40000, subtype="FLOAT")
            converted = embedding(path)
            self.assertGreater(score(original, converted), 0.98)
            # A deterministic, different synthetic source must be less similar.
            backing = embedding(ROOT / "demo/music.wav")
            self.assertLess(score(original, backing), score(original, converted) - 0.15)


if __name__ == "__main__":
    unittest.main()
