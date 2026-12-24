"""In-memory 16 kHz DSP fixtures for the 100 Hz melody tracker."""
import unittest

import numpy as np

from vocal_pitch import guard_melody


def probe(hz):
    phase = np.cumsum(np.repeat(hz.astype(np.float64), 160)) * (2 * np.pi / 16000)
    return (.16*np.sin(phase) + .20*np.sin(2*phase) +
            .13*np.sin(3*phase) + .08*np.sin(4*phase)).astype(np.float32)


class MelodyGuardTest(unittest.TestCase):
    def check_guard(self, samples, hz, expected, spans):
        x, f = samples.copy(), hz.copy()
        result, intervals = guard_melody(x, f)
        np.testing.assert_array_equal(x, samples)
        np.testing.assert_array_equal(f, hz)
        self.assertEqual(intervals, spans)
        changed = np.zeros(len(hz), dtype=bool)
        for a, b in spans:
            changed[a:b] = True
        np.testing.assert_array_equal(result[~changed], hz[~changed])
        np.testing.assert_allclose(result[changed], expected[changed], atol=2.)

    def test_tracker_briefly_follows_weaker_interference(self):
        main = np.full(90, 277., dtype=np.float32)
        other = np.full_like(main, 233.)
        tracked = main.copy()
        tracked[33:44] = other[33:44]
        self.check_guard(probe(main) + .22*probe(other), tracked, main, [(33, 44)])

    def test_two_brief_excursions_count_as_one_region(self):
        main = np.full(90, 310., dtype=np.float32)
        tracked = main.copy()
        tracked[33:38] = 220.
        tracked[40:43] = 225.
        self.check_guard(probe(main), tracked, main, [(33, 43)])

    def test_real_short_ornament_is_supported_by_the_signal(self):
        tracked = np.full(90, 277., dtype=np.float32)
        tracked[33:44] = 233.
        self.check_guard(probe(tracked), tracked, tracked, [])

    def test_preserve_light_vibrato(self):
        hz = (242 + 4*np.sin(2*np.pi*5*np.arange(90)/100)).astype(np.float32)
        self.check_guard(probe(hz), hz, hz, [])

    def test_silence_and_unvoiced_gaps_do_not_authorize_repairs(self):
        hz = np.full(90, 277., dtype=np.float32)
        hz[33:44] = 233.
        self.check_guard(np.zeros(160*len(hz), dtype=np.float32), hz, hz, [])
        hz[33:44] = 0.
        self.check_guard(probe(np.full_like(hz, 277.)), hz, hz, [])


if __name__ == '__main__':
    unittest.main()
