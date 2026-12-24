"""Pitch-aware EQ checks using synthetic vowels, whistles and noise."""
import json
import unittest

import numpy as np

from vocal_tone import apply_tone


RATE = 40000
HOP = RATE // 100


def interval(a, b):
    return slice(a * HOP, b * HOP)


def phrase(frames=300):
    t = np.arange(frames * HOP) / RATE
    x = sum(gain * np.sin(2 * np.pi * hz * t) for hz, gain in
            [(160, .15), (320, .08), (800, .09), (1440, .075), (2880, .025)])
    return x.astype('float32'), np.full(frames, 160.)


def add_tone(x, start, end, hz, amplitude):
    segment = x[interval(start, end)]
    segment += amplitude * np.sin(2 * np.pi * hz * np.arange(len(segment)) / RATE)


def partials(x, frequencies):
    # Compare complex coefficients, including phase, in the sustained vowel.
    segment = x[interval(120, 180)]
    indices = np.rint(np.array(frequencies) * len(segment) / RATE).astype(int)
    return np.fft.rfft(segment)[indices] / len(segment)


class VocalToneTest(unittest.TestCase):
    def test_isolated_whistle_and_mud_bounded_without_changing_other_partials(self):
        for frequency, gain, kind, other, limit in [
                (3600, .17, 'harsh_seconds', 'mud_seconds', 4.8),
                (320, .34, 'mud_seconds', 'harsh_seconds', 3.2)]:
            with self.subTest(kind=kind):
                x, f0 = phrase()
                add_tone(x, 100, 200, frequency, gain)
                original = x.copy()
                y, stats = apply_tone(x, RATE, f0, 45)
                z, full = apply_tone(x, RATE, f0, 100)
                np.testing.assert_array_equal(original, x)
                self.assertEqual(y.dtype, np.float32)
                self.assertEqual(x.shape, y.shape)
                self.assertAlmostEqual(stats[kind], 1., delta=.1)
                self.assertEqual(stats[other], 0)
                self.assertTrue(0 < stats['tone_peak_db'] <= limit * .45)
                self.assertTrue(stats['tone_peak_db'] < full['tone_peak_db'] <= limit)
                dry, studio, maxed = (partials(a, [frequency])[0] for a in (x, y, z))
                self.assertLess(abs(studio), abs(dry) * .9)
                self.assertLess(abs(maxed), abs(studio))
                self.assertGreaterEqual(abs(maxed / dry), 10**(-limit / 20) - 1e-5)
                self.assertAlmostEqual(np.angle(studio / dry), 0., delta=1e-5)
                protected = [160, 800, 1440, 2880]
                np.testing.assert_allclose(partials(z, protected), partials(x, protected),
                                           atol=2e-6)
                np.testing.assert_array_equal(y[:80 * HOP], x[:80 * HOP])
                np.testing.assert_array_equal(y[220 * HOP:], x[220 * HOP:])

    def test_clean_vowel_vibrato_and_bypass_are_exact(self):
        x, f0 = phrase()
        np.testing.assert_array_equal(apply_tone(x, RATE, f0, 100)[0], x)
        t = np.arange(len(x)) / RATE
        hz = 320 + 12 * np.sin(2 * np.pi * 5 * t)
        phase = 2 * np.pi * np.cumsum(hz) / RATE
        vibrato = (.35 * np.sin(phase) + .08 * np.sin(2 * phase)).astype('float32')
        np.testing.assert_array_equal(apply_tone(vibrato, RATE, hz[::HOP], 100)[0], vibrato)
        add_tone(x, 0, 300, 3600, .22)
        for strength, pitch in [(0, f0), (100, f0 * 0)]:
            y, stats = apply_tone(x, RATE, pitch, strength)
            np.testing.assert_array_equal(y, x)
            self.assertFalse(any(stats.values()))

    def test_unvoiced_gap_and_noise_with_spurious_pitch_remain_untouched(self):
        x, f0 = phrase()
        add_tone(x, 0, 300, 3600, .22)
        f0[140:165] = 0
        gap = interval(140, 165)
        y, stats = apply_tone(x, RATE, f0, 100)
        self.assertGreater(stats['harsh_seconds'], 2)
        np.testing.assert_array_equal(y[gap], x[gap])
        hiss = np.random.default_rng(42).normal(0., .03, len(x)).astype('float32')
        add_tone(hiss, 100, 200, 3600, .12)
        np.testing.assert_array_equal(apply_tone(hiss, RATE, f0, 100)[0], hiss)

    def test_context_matches_whole_render_and_report_counts_only_the_core(self):
        x, f0 = phrase(900)
        add_tone(x, 390, 515, 3600, .17)
        add_tone(x, 160, 250, 320, .34)
        y, all_stats = apply_tone(x, RATE, f0, 45)
        whole, stats = apply_tone(x, RATE, f0, 45, slice(400, 500))
        block, local = apply_tone(x[interval(140, 760)], RATE, f0[140:760], 45,
                                  slice(260, 360))
        self.assertGreater(all_stats['mud_seconds'], 0)
        self.assertEqual(stats['mud_seconds'], 0)
        self.assertEqual(stats['harsh_seconds'], 1)
        self.assertEqual(stats, local)
        np.testing.assert_array_equal(y, whole)
        np.testing.assert_allclose(whole[interval(400, 500)], block[interval(260, 360)],
                                   atol=1e-7)

    def test_full_length_masks_match_core_stats_and_reset_on_bypass(self):
        x, f0 = phrase()
        add_tone(x, 50, 130, 320, .34)
        add_tone(x, 150, 250, 3600, .17)
        masks = {}
        core = slice(90, 210)
        _, stats = apply_tone(x, RATE, f0, 45, core, masks=masks)
        self.assertEqual(json.loads(json.dumps(stats)), stats)
        for name in ('harsh', 'mud'):
            active = masks[name]
            self.assertEqual(active.shape, f0.shape)
            self.assertEqual(active.dtype, np.bool_)
            self.assertGreater(active.sum(), active[core].sum())
            self.assertGreater(active[core].sum(), 0)
            self.assertEqual(stats[name + '_seconds'], active[core].sum() / 100)
        apply_tone(x, RATE, f0, 0, core, masks=masks)
        for name in ('harsh', 'mud'):
            self.assertEqual(masks[name].shape, f0.shape)
            self.assertFalse(masks[name].any())

    def test_partial_frames_silence_and_validation(self):
        x, f0 = phrase()
        add_tone(x, 100, 300, 3600, .22)
        for n in (0, 11, HOP + 3, len(x) - 27):
            pitch = f0[:(n + HOP - 1) // HOP]
            y, stats = apply_tone(x[:n], RATE, pitch, 100, slice(0, 0))
            self.assertEqual(len(y), n)
            self.assertTrue(np.isfinite(y).all())
            self.assertFalse(any(stats.values()))
            np.testing.assert_array_equal(apply_tone(x[:n] * 0, RATE, pitch, 100)[0], 0)
        for pitch, amount in [(f0[:-1], 45), (f0 * np.nan, 45), (f0, -1), (f0, 101)]:
            with self.assertRaises(ValueError):
                apply_tone(x, RATE, pitch, amount)
        x[0] = np.nan
        with self.assertRaises(ValueError):
            apply_tone(x, RATE, f0, 45)


class VocalRegisterTest(unittest.TestCase):
    def test_register_changes_balance_without_pitch_or_timing_shift(self):
        # Both tests isolate register shaping by disabling the legacy EQ.
        # Measure ratios so that a simple gain change cannot pass.
        for name, hz, harmonics, levels in [
                ('low', 120, (1, 2, 5, 8), (.045, .035, .12, .085)),
                ('high', 400, (1, 2, 4, 8), (.095, .065, .14, .12))]:
            with self.subTest(register=name):
                x = np.zeros(300 * HOP, dtype='float32')
                freqs = [hz * h for h in harmonics]
                for freq, level in zip(freqs, levels):
                    add_tone(x, 0, 300, freq, level)
                original = x.copy()
                f0 = np.full(300, float(hz))
                masks = {}
                core = slice(100, 200)
                y, report = apply_tone(x, RATE, f0, 0, core, masks=masks,
                                       range_tone=75, center_hz=180.)
                np.testing.assert_array_equal(x, original)
                self.assertEqual(y.shape, x.shape)
                self.assertEqual(y.dtype, x.dtype)
                self.assertTrue(np.isfinite(y).all())
                before, after = partials(x, freqs), partials(y, freqs)

                def balance(coeffs):
                    return np.linalg.norm(coeffs[:2]) / np.linalg.norm(coeffs[2:])

                self.assertGreater(balance(after), 1.01 * balance(before))
                np.testing.assert_allclose(np.angle(after / before), 0., atol=1e-3)
                for key in ('high', 'low'):
                    self.assertEqual(masks[key].shape, f0.shape)
                    self.assertEqual(masks[key].dtype, np.bool_)
                    self.assertEqual(report[key + '_seconds'], masks[key][core].sum()/100)
                    self.assertEqual(report[key + '_seconds'], 1. if key == name else 0.)

    def test_register_respects_midrange_unvoiced_and_silent_frames(self):
        x, _ = phrase()
        f0 = np.full(300, 160.)
        y, _ = apply_tone(x, RATE, f0, 0, range_tone=75, center_hz=160.)
        np.testing.assert_array_equal(y, x)
        f0[110:130] = 0
        x[interval(180, 210)] = 0
        y, report = apply_tone(x, RATE, f0, 0, range_tone=100, center_hz=240.)
        self.assertGreater(report['low_seconds'], 0.)
        np.testing.assert_array_equal(y[interval(110, 130)], x[interval(110, 130)])
        np.testing.assert_array_equal(y[interval(185, 205)], 0.)

    def test_disabled_register_keeps_legacy_eq_and_validates_strength(self):
        x, f0 = phrase()
        add_tone(x, 50, 250, 3600, .18)
        expected, before = apply_tone(x, RATE, f0, 45)
        self.assertGreater(before['harsh_seconds'], 0.)
        actual, after = apply_tone(x, RATE, f0, 45, range_tone=0, center_hz=240.)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(after, before)
        for amount in (-1, 101, np.nan):
            with self.assertRaises(ValueError):
                apply_tone(x, RATE, f0, 45, range_tone=amount)


if __name__ == '__main__':
    unittest.main()
