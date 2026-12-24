"""Regression tests with synthetic dry takes only. No GPU or live library."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from audition import render_pair
from library import uid, write
from refinement import _process, _peak_guard, _singing_center, render
from vocal_repair import original_model
from vocal_shift import shift_notes


class FixedPitch:
    def infer_from_audio(self,x):
        return np.full(len(x)//160+1,224.,dtype='float32')


class RefineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.settings = dict(preset='studio', tune=35, stability=40, vibrato=90,
                             level=45, breath=30, repair=True)

    def test_pitch_shift_and_protected_regions(self):
        # A3 detuned by 31 cents, with a protected section and leading gap.
        hz = np.full(400,224.)
        hz[:25] = 0
        target = np.where(hz>0,220.,0.)
        blocked = np.zeros(len(hz),bool)
        blocked[-50:] = True
        x = np.sin(np.arange(160000)*2*np.pi*224/40000).astype('float32')
        y,mask = shift_notes(x,40000,hz,target,blocked)
        for region in (slice(0,25*400),slice(-50*400,None)):
            np.testing.assert_array_equal(x[region],y[region])
        self.assertEqual(mask.sum(),325)
        self.assertEqual(np.argmax(abs(np.fft.rfft(y[40000:-40000]))),440)
        self.assertAlmostEqual(np.std(y),np.std(x),delta=.004)
        self.assertLess(np.max(abs(np.diff(y))),.045)
        same,mask = shift_notes(x,40000,hz,hz+.01,blocked)
        self.assertFalse(mask.any())
        np.testing.assert_array_equal(x,same)

    def test_non_integral_end_longer_than_one_block(self):
        raw, ref = self.tmp/'dry.wav', self.tmp/'vocals.wav'
        size = 43*40000+313
        x = (.25*np.sin(2*np.pi*224*np.arange(size)/40000)).astype('float32')
        x[31*40000:32*40000] = 0
        sf.write(raw,x,40000,subtype='PCM_24')
        sf.write(ref,x,44100,subtype='PCM_24')  # shorter than dry
        output = self.tmp/'out.wav'
        with sf.SoundFile(raw) as dry, sf.SoundFile(ref) as guide:
            report = _process(dry,guide,output,self.settings,{},lambda *_:None,0,FixedPitch())
        y,rate = sf.read(output)
        self.assertEqual((rate,len(y)),(40000,size))
        self.assertTrue(np.isfinite(y).all())
        self.assertGreater(report['tuned_seconds'],38)
        self.assertEqual(np.max(abs(y[31*40000:32*40000])),0)
        self.assertLess(np.max(abs(np.diff(y))),.015)
        self.assertRaises(ValueError,render,raw,ref,raw,self.settings,{})

    def test_preview_stages_are_distinct_and_positioned(self):
        raw = self.tmp/'dry.wav'
        x = .25*np.sin(2*np.pi*223*np.arange(20*40000)/40000)
        sf.write(raw,x,40000,subtype='PCM_24')
        with patch('audition._preview_refine',side_effect=lambda path,src,data,*args:data*.5):
            dry,refined,start = render_pair(raw,4.253,'off',0,refine=self.settings,origin={})
            before,polished,start2 = render_pair(raw,4.253,'warm',60,refine=self.settings,origin={})
        self.assertEqual(start,start2)
        self.assertEqual(start,4.253)
        self.assertEqual(before,refined)
        self.assertNotEqual(before,polished)
        read = lambda blob:sf.read(BytesIO(blob))[0]
        np.testing.assert_allclose(read(dry)*.5,read(refined),atol=1.5e-7)

    def test_register_uses_this_versions_singing_samples_only(self):
        bank, first, latest = uid(), uid(), uid()
        folder = self.tmp/bank
        def row(id, note, kind='melody'):
            pitches = [0.]*128
            pitches[note] = 20.
            return dict(id=id, guide_step=kind, pitches=pitches)
        write(folder/'info.json',dict(id=bank,current=latest,
              versions=[dict(id=first,sample_ids=['a','talk']),dict(id=latest,sample_ids=['b'])],
              samples=[row('a',57),row('talk',40,'speech'),row('b',50)]))
        for key in (first,latest):
            path = folder/'versions'/key
            path.mkdir(parents=True)
            (path/'voice.safetensors').touch()
        with patch('vocal_repair.VOICES', self.tmp):
            self.assertAlmostEqual(_singing_center(dict(voice=bank,voice_version=first)),220.)
            self.assertAlmostEqual(_singing_center(dict(voice=bank,voice_version=latest)),146.83,places=2)
            self.assertEqual(_singing_center(dict(voice=bank,voice_version=uid())),180.)
            self.assertEqual(_singing_center({}),180.)

    def test_patch_model_is_pinned_or_skipped(self):
        voice, v1, v2 = uid(),uid(),uid()
        folder = self.tmp/voice
        write(folder/'info.json', dict(id=voice,current=v2,versions=[dict(number=1,id=v1),dict(number=2,id=v2)]))
        saved = folder/'versions'/v1/'voice.safetensors'
        saved.parent.mkdir(parents=True)
        saved.touch()
        with patch('vocal_repair.VOICES',self.tmp):
            self.assertEqual(original_model(dict(voice=voice,name='测试 · V1')),saved)
            self.assertEqual(original_model(dict(voice=voice,voice_version=v1)),saved)
            self.assertIsNone(original_model(dict(voice=voice)))
            self.assertIsNone(original_model(dict(voice=voice,name='测试 · V1',voice_version=v2)))
            (saved.parent/'saturation.json').touch()
            self.assertIsNone(original_model(dict(voice=voice,voice_version=v1)))

    def test_peak_protection_is_local(self):
        x = np.full(12000,.3,dtype='float32')
        x[6000] = 1.6
        y = _peak_guard(x.copy())
        self.assertLess(np.max(y),.986)
        np.testing.assert_array_equal(y[:4000],x[:4000])
