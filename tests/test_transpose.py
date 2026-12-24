"""Local audio integration checks using impulses and stationary test signals."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from transpose import RATE, shift_track


class TransposeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.input = self.root/'原分轨.wav'
        self.dest = self.root/'新分轨.wav'

    def write(self, x):
        sf.write(self.input, x, RATE, subtype='FLOAT')

    def test_frequency_channel_order_and_original_file(self):
        t = np.arange(3*RATE+19)/RATE
        self.write(.1*np.sin(2*np.pi*t[:,None]*[367., 839.]))
        before = self.input.read_bytes()
        for semi, vocal in [(-8,False),(4,True)]:
            with self.subTest(shift=semi):
                dest = self.root/f'{semi}.wav'
                shift_track(self.input,dest,semi,vocal=vocal)
                y, rate = sf.read(dest)
                self.assertEqual((rate,y.shape),(RATE,(len(t),2)))
                self.assertEqual(sf.info(dest).subtype,'FLOAT')
                self.assertTrue(np.isfinite(y).all())
                samples = y[RATE:2*RATE]*np.hanning(RATE)[:,None]
                peaks = np.argmax(np.abs(np.fft.rfft(samples,axis=0)),axis=0)
                np.testing.assert_allclose(peaks,np.array([367.,839.])*2**(semi/12),atol=1.5)
        self.assertEqual(self.input.read_bytes(),before)

    def test_transient_positions_both_ends_and_identical_channels(self):
        n = 5*RATE+283
        marks = [840,12761,56321,92789,161223,n-790]
        impulses = np.zeros((n,2),dtype='float32')
        impulses[marks] = .6
        self.write(impulses)
        for semi in (-11,-8,3,10):
            with self.subTest(shift=semi):
                dest = self.root/f'{semi}.wav'
                shift_track(self.input,dest,semi)
                out = sf.read(dest)[0]
                self.assertEqual(out.shape,impulses.shape)
                np.testing.assert_allclose(out[:,0],out[:,1],atol=1e-6)
                for mark in marks:
                    excerpt = np.abs(out[mark-720:mark+720,0])
                    self.assertGreater(excerpt.max(),.015)
                    self.assertLess(abs(excerpt.argmax()-720),RATE*.004)

    def test_zero_is_lossless_short_silence_keeps_length(self):
        self.write(np.zeros((83,2)))
        shift_track(self.input,self.dest,0)
        self.assertEqual(self.dest.read_bytes(),self.input.read_bytes())
        shifted = self.root/'silence.wav'
        shift_track(self.input,shifted,-7)
        np.testing.assert_array_equal(sf.read(shifted)[0],np.zeros((83,2)))

    def test_range_invalid_sample_and_failure_safety(self):
        self.write(np.zeros((RATE,2)))
        for semi in [-12,12,1.5,True,'3']:
            with self.assertRaises(ValueError):
                shift_track(self.input,self.dest,semi)
        with self.assertRaises(ValueError):
            shift_track(self.input,self.input,1)
        with patch('transpose.subprocess.run',side_effect=OSError):
            with self.assertRaisesRegex(ValueError,'变调失败'):
                shift_track(self.input,self.dest,2)
        self.assertFalse(self.dest.exists())
        self.write(np.full((RATE,2),np.nan))
        with self.assertRaises(ValueError):
            shift_track(self.input,self.dest,1)
        self.assertFalse(self.dest.exists())


if __name__ == '__main__':
    unittest.main()
