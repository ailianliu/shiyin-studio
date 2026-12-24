"""Personal tuning coverage with isolated synthetic recordings and settings."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError
import soundfile as sf

import personal
import profiles
import studio
from library import uid, write


class PersonalTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(profiles,'VOICES',root))
        self.enterContext(patch.object(studio,'VOICES',root))
        self.enterContext(patch.object(studio,'child',None))
        bank = profiles.new_profile('测试')
        self.bank = bank
        self.root = root/bank['id']
        self.row = dict(id=uid(),enabled=True,voiced=10.,guide_step='melody',pitches=[0.]*128)
        self.row['pitches'][52] = 10.
        bank['samples'].append(self.row)
        self.folder = self.version()
        t = np.arange(80000)/40000
        self.x = (.2*np.sin(2*np.pi*180*t)+.07*np.sin(2*np.pi*360*t)+
                  .08*np.sin(2*np.pi*1260*t)+.022*np.sin(2*np.pi*3240*t))
        p = self.root/'samples'/self.row['id']
        p.mkdir(parents=True)
        sf.write(p/'clean.wav',self.x,40000)
        self.ref = self.root/'reference.wav'
        sf.write(self.ref,self.x,40000)

    def version(self):
        key = uid()
        folder = self.root/'versions'/key
        folder.mkdir(parents=True)
        (folder/'voice.safetensors').touch()
        v = dict(id=key,number=len(self.bank['versions'])+1,total_epochs=15,
                 sample_ids=[self.row['id']],duration=10.)
        self.bank['versions'].append(v)
        profiles.activate(self.bank,key)
        return folder

    def test_uses_matching_phrase_without_writing_recordings(self):
        source = self.folder/'resynthesis.wav'
        t = np.arange(len(self.x))/40000
        sf.write(source,self.x-.02*np.sin(2*np.pi*1260*t)+.009*np.sin(2*np.pi*360*t),40000)
        old = {p:p.read_bytes() for p in self.root.rglob('*.wav')}
        personal.upgrade(self.root,self.bank)
        item = profiles.summary(self.bank)['personal']
        self.assertEqual(item['recommended']['beauty'],'clear')
        self.assertEqual(item['recommended']['blend'],.45)
        self.assertIsNone(item['custom'])
        self.assertEqual({p:p.read_bytes() for p in self.root.rglob('*.wav')},old)
        self.assertNotIn('pitches',str(item))

    def test_custom_is_persistent_and_version_specific(self):
        personal.upgrade(self.root,self.bank)
        bank = self.bank
        folder = self.folder
        recommendation = personal.load(folder)['recommended']
        custom = dict(recommendation,blend=.55,beauty='warm',vocal_db=-2,reverb=18)
        request = personal.SaveTuning(version=folder.name,settings=custom)
        result = studio.personal_settings(bank['id'],request)
        self.assertEqual(result['personal']['custom'],custom)
        another = self.version()
        personal.upgrade(self.root,bank)
        self.assertIsNone(personal.load(another)['custom'])
        with self.assertRaises(studio.HTTPException) as error:
            studio.personal_settings(bank['id'],request)
        self.assertEqual(error.exception.status_code,409)
        profiles.activate(bank,folder.name)
        self.assertEqual(profiles.summary(bank)['personal']['custom'],custom)
        studio.personal_settings(bank['id'],personal.SaveTuning(version=folder.name,settings=None))
        restored = personal.load(folder)
        self.assertEqual(restored['recommended'],recommendation)
        self.assertIsNone(restored['custom'])

    def test_bad_values_and_song_controls_cannot_be_saved(self):
        personal.upgrade(self.root,self.bank)
        item = personal.load(self.folder)['recommended']
        for key,value in [('blend',.54),('reverb',101),('octave',1),('delay_ms',120),
                          ('beauty','x'),('vocal_db',True),('refine',dict(level=101)),
                          ('refine',dict(range_tone=101)),('refine',dict(range_tone=True))]:
            with self.assertRaises(ValidationError):
                personal.SaveTuning(version=self.folder.name,settings={**item,key:value})

    def test_disabled_speech_and_distorted_models_are_ignored(self):
        for row in [dict(self.row,enabled=False),dict(self.row,guide_step='speech')]:
            self.assertIsNone(personal.calibrate(self.root,self.folder,self.ref,[row]))
        (self.folder/'saturation.json').touch()
        personal.upgrade(self.root,self.bank)
        self.assertIsNone(personal.load(self.folder))
        self.assertFalse((self.folder/'personal.json').exists())

    def test_damaged_settings_do_not_break_the_voice_library(self):
        write(self.folder/'personal.json',{'custom':'invalid'})
        self.assertIsNone(profiles.summary(self.bank)['personal'])
