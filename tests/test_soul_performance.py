"""Synthetic F0 fixtures only. No audio files, model weights or GPU required."""
import unittest

import numpy as np

from soul_performance import shape_pitch


def _hz(cents):
    return 440*np.exp2(cents/1200.)


def _cents(hz):
    return 1200*np.log2(hz.astype(np.float64)/440.)


class PitchPerformanceTest(unittest.TestCase):
    def test_exact_bypass_and_no_input_mutations(self):
        hz = np.r_[np.zeros(7), np.linspace(215, 224, 260), 0.]
        saved = hz.copy()
        for style, amount in (("original", 90), ("steady", 0), ("expressive", 0)):
            out = shape_pitch(hz, style, amount)
            self.assertEqual(out.dtype, np.float32)
            self.assertFalse(np.shares_memory(out, hz))
            np.testing.assert_array_equal(out, hz.astype(np.float32))
        shape_pitch(hz, "expressive", 85)
        np.testing.assert_array_equal(saved, hz)
        self.assertEqual(shape_pitch([], "steady").shape, (0,))

    def test_steady_reduces_wobble_and_avoids_hard_tuning(self):
        t = np.arange(300)/100
        original = 18 + 10*np.sin(2*np.pi*19*t)
        hz = _hz(original)
        stable = _cents(shape_pitch(hz, "steady", 100))
        midway = _cents(shape_pitch(hz, "steady", 50))
        self.assertLess(np.std(stable[20:-20]), .6*np.std(original[20:-20]))
        self.assertLess(abs(np.mean(stable)), .5*abs(np.mean(original)))
        self.assertGreater(np.std(stable[20:-20]), 1.)
        np.testing.assert_allclose(midway, (original+stable)/2, atol=.001)

    def test_preserve_slides_turns_and_existing_vibrato(self):
        t = np.arange(300)/100
        slide = 200*t
        turn = 65*np.sin(4*np.pi*t)
        tail = 23*np.sin(2*np.pi*5.4*t) * np.clip((t-.65)/.2, 0, 1)
        for style in ("steady", "expressive"):
            for original in (slide, turn):
                shaped = _cents(shape_pitch(_hz(original), style, 100))
                np.testing.assert_allclose(shaped, original, atol=4)
            shaped = _cents(shape_pitch(_hz(tail), style, 100))
            self.assertGreater(np.corrcoef(shaped[110:], tail[110:])[0, 1], .99)
            self.assertGreater(np.std(shaped[110:]), .86*np.std(tail[110:]))
            self.assertLess(np.std(shaped[110:]), 1.08*np.std(tail[110:]))

    def test_expressive_gradual_natural_vibrato(self):
        for fps in (50, 100, 200):
            with self.subTest(fps=fps):
                flat = np.full(4*fps, 440, dtype="float32")
                result = shape_pitch(flat, "expressive", 100, fps)
                depth = _cents(result)
                self.assertLess(np.max(np.abs(depth[:fps//5])), .01)
                self.assertGreater(np.std(depth[fps:]), 12.)
                self.assertLess(np.max(np.abs(depth)), 32.)
                self.assertLess(abs(np.mean(depth)), 1.)
                bins = np.fft.rfftfreq(3*fps, 1/fps)
                peak = bins[np.abs(np.fft.rfft(depth[fps:])).argmax()]
                self.assertTrue(4.5 < peak < 6.2)
                np.testing.assert_array_equal(result, shape_pitch(flat, "expressive", 100, fps))
                np.testing.assert_array_equal(flat, 440)
                short = flat[:int(.35*fps)]
                np.testing.assert_array_equal(shape_pitch(short, "expressive", 100, fps), short)

    def test_voicing_octaves_and_short_events(self):
        hz = np.r_[np.zeros(20), np.full(200, 220.), 440., np.full(100, 220.),
                   np.full(175, 440.), np.zeros(4), -1., 290., np.zeros(6)].astype("float32")
        voiced = hz > 0
        for style in ("steady", "expressive"):
            out = shape_pitch(hz, style, 100)
            np.testing.assert_array_equal(out[~voiced], hz[~voiced])
            np.testing.assert_array_equal(out[[219, 220, 221, 320, 321]], hz[[219, 220, 221, 320, 321]])
            self.assertLess(np.max(np.abs(_cents(out[voiced])-_cents(hz[voiced]))), 42.01)

    def test_five_minute_song(self):
        t = np.arange(5*60*100)/100
        melody = 100*((np.floor(t/.9) % 14)-7)
        hz = _hz(melody + 8*np.sin(2*np.pi*t))
        hz[(t % 6) < .45] = 0
        result = shape_pitch(hz, "expressive", 66)
        self.assertEqual(result.shape, (30000,))
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_array_equal(hz > 0, result > 0)
        self.assertGreater(np.std(result-hz), .25)

    def test_reject_invalid_arguments(self):
        for bad in (True, -1, 101, 3.14):
            with self.assertRaises(ValueError):
                shape_pitch([440], strength=bad)
        for invalid in (0., -100, np.inf, np.nan):
            with self.assertRaises(ValueError):
                shape_pitch([440], fps=invalid)
        for invalid in (440, [[440]], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                shape_pitch(invalid)
        with self.assertRaises(ValueError):
            shape_pitch([440], "unknown")
