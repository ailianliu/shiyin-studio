"""Synthetic 100 Hz note tracks. No user recordings or model files."""
import unittest

import numpy as np

from vocal_pitch import plan_pitch


def hz(cents):
    return 440*np.exp2(np.asarray(cents)/1200.)


def cents(hz):
    return 1200*np.log2(hz/440.)


class PitchPlanTest(unittest.TestCase):
    def test_bypass_gaps_and_input_integrity(self):
        raw = np.r_[0., 0., hz(np.linspace(-30, 28, 180)), 0., 330., 0.]
        guide = np.full_like(raw, 440.)
        for dtype in (np.float32, np.float64):
            x, ref = raw.astype(dtype), guide.astype(dtype)
            y, changed = plan_pitch(x, ref, 0, 0, 100, False)
            self.assertEqual(y.dtype, dtype)
            self.assertEqual(changed.dtype, bool)
            self.assertFalse(np.shares_memory(y, x))
            self.assertFalse(changed.any())
            np.testing.assert_array_equal(y, x)
            y, _ = plan_pitch(x, ref)
            np.testing.assert_array_equal(y[x == 0], 0)
            np.testing.assert_array_equal(y[-3:], x[-3:])
            np.testing.assert_array_equal(x, raw.astype(dtype))
            np.testing.assert_array_equal(ref, guide.astype(dtype))
        for short in ([], [0.], [110.], [0.]*100):
            y, changed = plan_pitch(short)
            self.assertFalse(changed.any())
            np.testing.assert_array_equal(y, short)

    def test_center_amount_and_reference(self):
        x = np.full(120, hz(-25))
        y, changed = plan_pitch(x, tune=40)
        self.assertFalse(changed.any())
        np.testing.assert_array_equal(y[:3], x[:3])
        np.testing.assert_array_equal(y[-3:], x[-3:])
        np.testing.assert_allclose(cents(y[10:-10]), -15, atol=.01)
        # An ambiguous midpoint is left alone unless the guide supports it.
        x = np.full(120, hz(50))
        np.testing.assert_allclose(plan_pitch(x)[0], x)
        guided, _ = plan_pitch(x, np.full(120, 440.), tune=100)
        np.testing.assert_allclose(cents(guided[10:-10]), 10, atol=.01)
        # A different octave is not evidence for an octave edit.
        np.testing.assert_allclose(plan_pitch(x, x*2)[0], x)

    def test_detuned_recording_keeps_its_reference_tuning(self):
        melody = np.repeat([20., 320., 520., 720., 1020.], 100)
        ref = hz(melody)
        x = ref.copy()
        x[200:300] *= hz(15)/440
        y, _ = plan_pitch(x, ref, tune=100)
        np.testing.assert_allclose(y[:200], ref[:200])
        np.testing.assert_allclose(y[220:280], ref[220:280])
        np.testing.assert_allclose(y[300:], ref[300:])
        np.testing.assert_allclose(plan_pitch(ref, tune=100)[0], ref)

    def test_steady_only_reduces_slow_drift(self):
        t = np.arange(400)/100.
        for rate in (4., 5.6):
            wobble = 28*np.sin(2*np.pi*rate*t)
            drift = np.linspace(25, -25, len(t))
            dry = hz(wobble + drift)
            y, _ = plan_pitch(dry, tune=0, stability=100, vibrato=100)
            interior = slice(30, -30)
            np.testing.assert_allclose(cents(y)[interior], wobble[interior], atol=2.)
            y, _ = plan_pitch(hz(wobble), tune=0, stability=0, vibrato=0)
            ratio = np.std(cents(y)[interior])/np.std(wobble[interior])
            self.assertTrue(.50 < ratio < .65)

    def test_intentional_slides_turns_and_short_notes(self):
        t = np.arange(300)/100
        for original in (120*t, 65*np.sin(4*np.pi*t), np.full(15, 21.)):
            x = hz(original)
            y, changed = plan_pitch(x, x, 100, 100, 0, True)
            self.assertFalse(changed.any())
            np.testing.assert_allclose(y, x, atol=.001)

    def test_only_short_jumps_with_stable_surroundings(self):
        x = np.full(250, 220.)
        x[30:35] *= 1.5
        x[120:128] *= .5
        guide = np.full_like(x, 220.)
        y, mask = plan_pitch(x, guide)
        np.testing.assert_array_equal(mask, x != guide)
        np.testing.assert_allclose(y, guide)
        np.testing.assert_array_equal(plan_pitch(x, guide, repair=False)[0], x)
        # A note also present on the reference should stay, as should a
        # sustained octave, an onset or a jump spanning a voiced gap.
        for i, j in ((0, 5), (30, 55), (80, 100), (245, 250)):
            gesture = guide.copy()
            gesture[i:j] *= 2
            y, mask = plan_pitch(gesture, guide)
            self.assertFalse(mask.any())
            np.testing.assert_allclose(y, gesture)
        x[120:122] = 0
        for ref in (x, None):
            y, mask = plan_pitch(x, ref)
            self.assertFalse(mask.any())
            np.testing.assert_allclose(y, x)

    def test_solitary_octave_without_guide(self):
        x = np.full(100, 220.)
        x[23:25] = 440.
        x[60:62] = 330.
        y, mask = plan_pitch(x, None, 0, 0, 100, True)
        np.testing.assert_array_equal(np.flatnonzero(mask), [23, 24])
        np.testing.assert_allclose(y[:60], 220.)
        np.testing.assert_array_equal(y[60:], x[60:])
        np.testing.assert_array_equal(plan_pitch(x, x)[0], x)

    def test_invalid_input(self):
        for bad in ([np.nan], [np.inf], [-1.], [[440.]], 220.):
            with self.assertRaises(ValueError):
                plan_pitch(bad)
        with self.assertRaises(ValueError):
            plan_pitch([220.], [])
        for bad in (True, -1, 55.5, 101):
            with self.assertRaises(ValueError):
                plan_pitch([440.], vibrato=bad)
        with self.assertRaises(ValueError):
            plan_pitch([440.], repair="off")


if __name__ == "__main__":
    unittest.main()
