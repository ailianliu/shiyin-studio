"""Synthetic, isolated checks for solo processing and the rendered mix."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

import mixing
from mixing import mix, polish


SR = 44100


class PolishTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory(prefix="独唱修饰 ")
        self.addCleanup(d.cleanup)
        root = Path(d.name)
        self.v, self.m, self.s, self.out = [root / (x+".wav") for x in ("原音", "音乐", "美声", "混音")]
        t = np.arange(SR*2)/SR
        self.source = sum(a*np.sin(2*np.pi*f*t) for a, f in
                          ((.08, 30), (.16, 170), (.06, 3200), (.023, 7000)))
        sf.write(self.v, self.source, SR, subtype="FLOAT")
        sf.write(self.m, .05*np.cos(2*np.pi*440*t), SR)

    def test_bypass_and_preservation(self):
        original = self.v.read_bytes(), self.m.read_bytes()
        mix(self.v, self.m, self.out)
        expected = self.out.read_bytes()
        for mode, amount in (("off", 100), ("bright", 0)):
            mix(self.v, self.m, self.out, beauty=mode, beauty_amount=amount, beauty_output=self.s)
            self.assertEqual(self.out.read_bytes(), expected)
            self.assertFalse(self.s.exists())
        polish(self.v, self.s, "off")
        y, _ = sf.read(self.s)
        np.testing.assert_array_equal(y[:, 0], self.source.astype("float32"))
        self.assertEqual((self.v.read_bytes(), self.m.read_bytes()), original)

    def test_timbre_and_loudness(self):
        def meter(path):
            with sf.SoundFile(path) as track:
                return 20*np.log10(mixing._gain(mixing._blocks(track, len(track)), -48, 0))
        dry = meter(self.v)
        ratios = {}
        for mode in ("warm", "bright", "natural"):
            self.assertEqual(polish(self.v, self.s, mode, 100), self.s)
            y, _ = sf.read(self.s)
            self.assertAlmostEqual(meter(self.s), dry, delta=.15)
            spec = np.abs(np.fft.rfft(y[:, 0]))
            self.assertLess(spec[60]/spec[340], .13)
            ratios[mode] = spec[6400]/spec[340]
        self.assertLess(ratios["warm"], ratios["natural"])
        self.assertLess(ratios["natural"], ratios["bright"])

    def test_stem_aligned_and_independent(self):
        source = np.zeros(40000*3)
        source[40000] = 1
        sf.write(self.v, source, 40000)
        events = []
        mix(self.v, self.m, self.out, beauty="natural", beauty_output=self.s,
            delay_ms=160, reverb=90, vocal_db=15, progress=lambda p, _: events.append(p))
        self.assertEqual(events, sorted(events))
        self.assertEqual(events[-1], 1)
        y, sr = sf.read(self.s)
        self.assertEqual((sr, y.shape), (SR, (SR*3, 2)))
        self.assertEqual(np.argmax(np.abs(y[:, 0])), SR)
        self.assertLess(np.abs(y).max(), .84)
        polish(self.v, self.s)
        np.testing.assert_array_equal(y, sf.read(self.s)[0])
        self.assertEqual(sf.info(self.out).frames, SR*2)

    def test_seams_and_silence(self):
        x = np.tile(self.source, 3)
        x = np.r_[x, x[:37]]
        sf.write(self.v, np.column_stack((x, .6*x)), SR, subtype="FLOAT")
        polish(self.v, self.s)
        y, _ = sf.read(self.s)
        with patch.object(mixing, "_BLOCK", 7*SR):
            polish(self.v, self.s)
        np.testing.assert_allclose(sf.read(self.s)[0], y, atol=1e-6)
        np.testing.assert_allclose(y[:, 1], y[:, 0]*.6, atol=1e-6)
        sf.write(self.v, np.zeros(12345), SR)
        polish(self.v, self.s)
        self.assertFalse(sf.read(self.s)[0].any())

    def test_sibilance_and_level(self):
        t = np.arange(SR*4)/SR
        x = .12 * np.sin(2*np.pi*330*t)
        x[SR:2*SR] += .18*np.sin(2*np.pi*7200*t[SR:2*SR])
        x[2*SR:] *= 3
        sf.write(self.v, x, SR, subtype="FLOAT")
        polish(self.v, self.s, "natural", 100)
        y = sf.read(self.s)[0][:, 0]
        def spectrum(z, sec):
            return np.abs(np.fft.rfft(z[sec*SR:(sec+1)*SR]))
        band = spectrum(y, 1)
        self.assertLess(band[7200]/band[330], 1.25)
        self.assertLess(spectrum(y, 3)[330]/spectrum(y, 0)[330], 2.95)

    def test_invalid_or_conflicting_inputs(self):
        for mode, amount in (("bad", 0), ("natural", -1), ("warm", 101), ("off", True)):
            with self.assertRaises(ValueError):
                polish(self.v, self.s, mode, amount)
        for target in (self.m, self.v, self.out):
            with self.assertRaises(ValueError):
                mix(self.v, self.m, self.out, beauty="bright", beauty_output=target)
        sf.write(self.v, np.full(SR, np.nan), SR, subtype="FLOAT")
        with self.assertRaises(ValueError):
            polish(self.v, self.s)
        self.assertFalse(self.s.exists())
