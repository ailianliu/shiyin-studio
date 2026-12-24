"""Fast offline checks of duet gating, model integrity and sample alignment."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

import duet
from separation import RATE, WINDOW, _split


class DuetTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.a, self.b = duet.paths(self.root, 'a'*32)

    def test_solo_protection_and_overlap(self):
        x = np.arange(WINDOW)/RATE
        male = np.column_stack([np.sin(2*np.pi*x*f) for f in (167,170)]).astype('float32')*.1
        female = np.column_stack([np.cos(2*np.pi*x*f) for f in (360,362)]).astype('float32')*.08
        male[x<2] = 0
        female[x>6] = 0
        ref = male+female
        output = duet._protect(ref, male*.98+female*.02)
        np.testing.assert_array_equal(output[x<1.9],0)
        np.testing.assert_allclose(output[x>6.1],male[x>6.1],atol=1e-7)
        overlap = (x>2.1)&(x<5.9)
        np.testing.assert_allclose(output[overlap],(male*.98+female*.02)[overlap],atol=1e-7)

    def test_brief_wrong_head_is_suppressed_but_sustained_turn_is_kept(self):
        t = np.arange(WINDOW)/RATE
        song = np.column_stack([np.sin(2*np.pi*t*f) for f in (239,242)]).astype('float32')*.12
        guess = np.zeros_like(song)
        error = (t>1.1)&(t<1.15)
        guess[error] = song[error]*.77
        guess[t>3] = song[t>3]
        fixed = duet._protect(song,guess)
        np.testing.assert_allclose(fixed[error],0.,atol=1e-7)
        np.testing.assert_allclose(fixed[t>3.1],song[t>3.1],atol=1e-7)

    def test_pair_adds_up_with_uneven_end_and_silence(self):
        song = self.root/'v.wav'
        data = np.random.default_rng(58).normal(0,.04,(WINDOW+92,2)).astype('float32')
        data[:RATE//2] = 0
        sf.write(song,data,RATE,subtype='FLOAT')
        with (sf.SoundFile(song) as inp,
              sf.SoundFile(self.a,'w',RATE,2,subtype='FLOAT') as out_a,
              sf.SoundFile(self.b,'w',RATE,2,subtype='FLOAT') as out_b):
            _split(inp,out_a,out_b,lambda x: duet._protect(x,x*.55),lambda *_: None,padding='constant')
        duet._check_tracks(self.a,self.b)
        a, b = sf.read(self.a)[0],sf.read(self.b)[0]
        self.assertEqual(a.shape,b.shape)
        np.testing.assert_allclose(a+b,data,atol=5e-8)
        sf.write(self.a,data*0,RATE)
        with self.assertRaisesRegex(ValueError,'男声'):
            duet._check_tracks(self.a,self.b)
        with self.assertRaisesRegex(ValueError,'女声'):
            duet._check_tracks(self.b,self.a)

    def test_rvc_gain_is_finite_during_partner_solo(self):
        from voice import _transfer_gain
        rms = np.array([.03,0.,0.,.06],dtype='float32')
        # Reproduce the signed rounding residue at the end of a sliding sum.
        filtered = np.array([.03,-2.e-17,0.,.06],dtype='float32')
        with patch('voice.uniform_filter1d',side_effect=[filtered,rms]), np.errstate(invalid='raise'):
            gain = _transfer_gain(rms,rms)
        self.assertTrue(np.isfinite(gain).all())
        np.testing.assert_array_equal(gain[1:3],0)
        self.assertGreater(gain[3],.9)

    def test_no_overwrite_or_unverified_checkpoint(self):
        with self.assertRaisesRegex(ValueError,'覆盖'):
            duet.separate(self.a,self.b,self.a,None)
        with patch.object(duet,'MODEL_PATH',self.root/'bad.ckpt'), patch.object(duet,'MODEL_BYTES',6):
            self.assertFalse(duet.ready())
            duet.MODEL_PATH.write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError,'setup_duet'):
                duet.verify()
