"""Automatic key choices and range extraction on synthetic note data."""
import unittest
import numpy as np

import keyfit


class KeyFitTest(unittest.TestCase):
    def test_voice_reference_uses_the_correct_training_run_and_singing_only(self):
        def row(key,kind,midi,count):
            bins=[0.]*128
            bins[midi]=count
            return dict(id=key,guide_step=kind,pitches=bins)
        p=dict(samples=[row('a','melody',48,8),row('b','variety',55,20),
                        row('c','variety',63,7),row('d','speech',32,80),
                        row('e','melody',71,100)])
        v=dict(sample_ids=['a','b','c','d'])
        self.assertEqual(keyfit.voice_range(p,v),(48,55,63))
        with self.assertRaisesRegex(ValueError,'清唱'):
            keyfit.voice_range(p,dict(sample_ids=['d']))
        with self.assertRaisesRegex(ValueError,'清唱'):
            keyfit.voice_range(p,None)

    def test_wrong_octaves_and_short_spikes_do_not_determine_the_key(self):
        f0=np.full(1500,330.)
        rms=np.ones(1500)*.2
        f0[::16]=660.
        f0[:650]=100.
        rms[:650]*=.003
        f0[-150:]=0.
        result=keyfit.song_range(f0,rms)
        np.testing.assert_allclose(result,69+12*np.log2(330/440))
        with self.assertRaises(ValueError):
            keyfit.song_range(f0,np.zeros_like(f0))
        with self.assertRaises(ValueError):
            keyfit.song_range(f0[:20],rms[:20])

    def test_transposition_in_both_directions_and_voice_only_octaves(self):
        singer=(47,52,60)
        for span in (0,2,6,12,17,25):
            lower=keyfit.choose_shift(singer,tuple(x+span for x in singer))
            higher=keyfit.choose_shift(singer,tuple(x-span for x in singer))
            self.assertEqual(higher,-lower)
            self.assertLessEqual(abs(lower),11)
            if span:
                self.assertLess(lower,0)
                self.assertLessEqual(abs(lower),span)
            else:
                self.assertEqual(lower,0)
        self.assertEqual(keyfit.pitch_octaves(-1),-1)
        self.assertEqual(keyfit.pitch_octaves(0,-9),-.75)
        with self.assertRaises(ValueError):
            keyfit.pitch_octaves(-1,-2)
