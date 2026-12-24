"""Synthetic checks for vocal protection and centre-only accompaniment edits."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from mixing import mix
from vocal_identity import TimbreGuard, _drifted


class TimbreTest(unittest.TestCase):
    def test_reference_can_veto_an_otherwise_close_result(self):
        self.assertFalse(_drifted([1,0],[.99,.1],None))
        self.assertTrue(_drifted([1,0],[.99,.1],[0,-1]))
        self.assertTrue(_drifted([1,0],[0,1],None))

    def test_revert_only_the_rejected_phrase(self):
        rate = 40000
        dry = np.full(rate*13, .25, dtype='float32')
        dry[rate*6:rate*7] = 0
        wet = dry*.8
        f0 = np.full(1300, 250.)
        f0[600:700] = 0
        guard = TimbreGuard({})
        guard.available = True
        with patch('similarity.embedding_samples', side_effect=[[1,0],[0,1],[1,0],[1,0]]):
            mask = guard.check(dry,wet,rate,f0)
        self.assertTrue(mask[:600].all())
        self.assertFalse(mask[700:].any())
        self.assertEqual((guard.protected,guard.checked),(600,1200))
        np.testing.assert_array_equal(wet[:6*rate],dry[:6*rate])
        np.testing.assert_array_equal(wet[7*rate:],dry[7*rate:]*.8)

    def test_short_or_unverifiable_phrases(self):
        x = np.full(80000,.2,dtype='float32')
        f0 = np.zeros(200)
        f0[10:90] = 330.
        guard = TimbreGuard({})
        guard.available = True
        with patch('similarity.embedding_samples',side_effect=OSError) as detect:
            self.assertFalse(guard.check(x,x.copy()*.9,40000,f0).any())
            detect.assert_not_called()
            f0[:] = 330.
            self.assertFalse(guard.check(x,x.copy()*.9,40000,f0).any())
            self.assertFalse(guard.available)
            self.assertEqual(guard.checked,0)


class MixTest(unittest.TestCase):
    rate = 44100

    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory()))
        self.t = np.arange(self.rate*8+67)/self.rate
        self.vocal = .1*np.sin(2*np.pi*1500*self.t)
        self.vocal[(self.t<1)|(self.t>6.7)] = 0
        self.mid = .12*np.sin(2*np.pi*2000*self.t)
        self.side = .05*np.sin(2*np.pi*1050*self.t)

    def render(self,mid,offset=0):
        p = self.path
        sf.write(p/'voice.wav',self.vocal,self.rate,subtype='FLOAT')
        sf.write(p/'bed.wav',np.stack([mid+self.side,mid-self.side],axis=1),self.rate,subtype='FLOAT')
        def run(focus):
            mix(p/'voice.wav',p/'bed.wav',p/'out.wav',focus=focus,delay_ms=offset,reverb=0)
            return sf.read(p/'out.wav')[0]
        return run(0),run(80)

    def test_midband_only_and_no_block_seam(self):
        dry,wet = self.render(self.mid)
        delta = dry-wet
        np.testing.assert_allclose(delta[:,0],delta[:,1],atol=3e-7)
        sel = (self.t>5.8)&(self.t<6.2)
        self.assertGreater(np.std(delta[sel]),.005)
        self.assertGreater(np.corrcoef(delta[sel,0],self.mid[sel])[0,1],.999)
        np.testing.assert_array_equal(wet[self.t>7.3],dry[self.t>7.3])
        np.testing.assert_array_equal(wet[self.t<.55],dry[self.t<.55])

    def test_voice_delay_defers_activity(self):
        dry,wet = self.render(self.mid,900)
        np.testing.assert_array_equal(wet[self.t<1.5],dry[self.t<1.5])
        self.assertGreater(np.std((wet-dry)[self.t>7]),.003)

    def test_stereo_sides_unchanged_when_mid_is_empty(self):
        dry,wet = self.render(self.mid*0)
        np.testing.assert_array_equal(wet,dry)
