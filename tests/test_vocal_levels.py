"""Synthetic syllables, pauses and noise. No recordings are needed."""
import unittest
import numpy as np
from scipy import signal

from vocal_levels import apply_levels


RATE = 40000
HOP = RATE // 100


def interval(a, b):
    return slice(a * HOP, b * HOP)


def phrase(frames=200):
    t = np.arange(frames * HOP) / RATE
    return (.2 * np.sin(2 * np.pi * 240 * t)).astype('float32'), np.full(frames, 240.)


def noise(length, low=400, high=4000):
    rng = np.random.default_rng(37)
    filt = signal.butter(3, [low, high], btype='bandpass', fs=RATE, output='sos')
    y = signal.sosfilt(filt, rng.standard_normal(length * HOP))
    return y / np.std(y)


class VocalLevelsTest(unittest.TestCase):
    def test_balances_uneven_words_preserving_contrast_and_input(self):
        x, f0 = phrase()
        x[interval(65, 85)] *= .3
        x[interval(110, 145)] *= 2.2
        x[interval(160, 180)] *= .01  # very faint residual
        orig = x.copy()
        quiet, loud = interval(70, 80), interval(120, 135)
        y, stats = apply_levels(x, RATE, f0, 45, 0)
        strong, _ = apply_levels(x, RATE, f0, 100, 0)
        np.testing.assert_array_equal(x, orig)
        np.testing.assert_array_equal(y[interval(160, 180)], x[interval(160, 180)])
        self.assertEqual(y.dtype, np.float32)
        self.assertEqual(y.shape, x.shape)
        self.assertLess(np.std(x[quiet]), np.std(y[quiet]))
        self.assertLess(np.std(y[quiet]), np.std(strong[quiet]))
        self.assertGreater(np.std(x[loud]), np.std(y[loud]))
        self.assertGreater(np.std(y[loud]), np.std(strong[loud]))
        self.assertGreater(np.std(strong[loud]), 2 * np.std(strong[quiet]))
        self.assertTrue(0 < stats['level_peak_db'] <= 2.25)
        self.assertEqual(stats['breath_seconds'], 0)

    def test_no_room_tone_lift_and_full_bypass(self):
        x, f0 = phrase()
        x[interval(50, 125)] = .017 * noise(75)
        f0[50:125] = 0
        for controls in [(0, 0), (100, 0), (0, 100), (100, 100)]:
            y, stats = apply_levels(x, RATE, f0, *controls)
            np.testing.assert_array_equal(x, y)
            self.assertEqual(stats['breath_seconds'], 0)

    def test_breath_attenuation_only_inside_gap_and_continuous_across_block(self):
        x, f0 = phrase(620)
        x[interval(470, 550)] = 0
        f0[470:550] = 0
        x[interval(492, 532)] = .017 * noise(40)
        y, report = apply_levels(x, RATE, f0, 0, 30)
        self.assertAlmostEqual(report['breath_seconds'], .4, delta=.02)
        self.assertEqual(report['level_peak_db'], 0)
        np.testing.assert_array_equal(x[:492 * HOP], y[:492 * HOP])
        np.testing.assert_array_equal(x[532 * HOP:], y[532 * HOP:])
        center = interval(500, 524)
        np.testing.assert_allclose(y[center], x[center] * 10**(-2.4/20), atol=1e-7)
        # With no following vocal onset the sound is not classified as a breath.
        f0[550:] = 0
        np.testing.assert_array_equal(apply_levels(x, RATE, f0, 0, 100)[0], x)

    def test_protect_short_consonants_hiss_and_tonal_residue(self):
        x, f0 = phrase()
        f0[50:125] = 0
        for start, burst in [(115, noise(10)), (70, noise(40, 5000, 9000)),
                             (70, np.cos(2 * np.pi * 1200 * np.arange(40 * HOP) / RATE))]:
            x[interval(50, 125)] = 0
            x[interval(start, start + len(burst) // HOP)] = .018 * burst
            y, report = apply_levels(x, RATE, f0, 100, 100)
            self.assertEqual(report['breath_seconds'], 0)
            np.testing.assert_array_equal(y, x)

    def test_short_and_partial_frames_and_validation(self):
        for length in (0, 1, 19, HOP + 17, 512 * HOP + 37):
            x = np.full(length, .08, dtype='float32')
            f0 = np.full((length + HOP - 1) // HOP, 240.)
            np.testing.assert_array_equal(apply_levels(x, RATE, f0, 100, 100)[0], x)
            np.testing.assert_array_equal(apply_levels(x, RATE, 0 * f0, 100, 100)[0], x)
            np.testing.assert_array_equal(apply_levels(x * 0, RATE, f0, 100, 100)[0], x * 0)
        with self.assertRaises(ValueError):
            apply_levels(x, RATE, f0[:-1], 30, 30)
        with self.assertRaises(ValueError):
            apply_levels(x, RATE, f0, -1, 30)
        x[0] = np.nan
        with self.assertRaises(ValueError):
            apply_levels(x, RATE, f0, 30, 30)


if __name__ == '__main__':
    unittest.main()
