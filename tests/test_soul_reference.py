"""Prompt selection with synthetic audio and a private temporary voice library."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

import profiles
import soul_reference as reference
from library import uid


SR = profiles.RATE


def phrase(seconds, hz=230):
    t = np.arange(round(seconds*SR)) / SR
    phase = 2*np.pi*hz*t + .5*np.sin(2*np.pi*5.3*t)
    return (.25*np.sin(phase) + .065*np.sin(2*phase)).astype('float32')


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        voices = patch.object(reference, 'VOICES', self.root)
        voices.start()
        self.addCleanup(voices.stop)
        self.info = profiles.new_profile('测试库')

    def clip(self, audio, step='free', enabled=True, voiced=None):
        key = uid()
        folder = self.root / self.info['id'] / 'samples' / key
        folder.mkdir(parents=True)
        sf.write(folder/'clean.wav', audio, SR, subtype='FLOAT')
        row = dict(id=key, name='录音 ' + key[:4], guide_step=step, enabled=enabled,
                   usable=len(audio)/SR, voiced=len(audio)/SR if voiced is None else voiced)
        self.info['samples'].append(row)
        return key, folder

    def check_wave(self, wave, meta):
        self.assertEqual(wave.dtype, np.float32)
        self.assertEqual(wave.ndim, 1)
        self.assertTrue(wave.flags.c_contiguous and np.isfinite(wave).all())
        self.assertTrue(.7 < np.max(np.abs(wave)) < .95)
        self.assertEqual(set(meta), {'id', 'name', 'start', 'seconds'})
        self.assertEqual(len(wave), meta['seconds'] * 24000)
        self.assertTrue(6 <= meta['seconds'] <= 12)

    def test_order_auto_and_manual_selection(self):
        speech, _ = self.clip(phrase(11), 'speech')
        free, _ = self.clip(phrase(8), 'free')
        del self.info['samples'][-1]['guide_step']
        sparse, _ = self.clip(phrase(7), 'melody', voiced=3)
        sung, _ = self.clip(phrase(7, 346), 'variety')
        disabled, _ = self.clip(phrase(12), 'melody', enabled=False)
        options = reference.choices(self.info)
        self.assertEqual([o['id'] for o in options], [sung, sparse, free, speech])
        self.assertEqual(options[2]['guide_step'], 'free')
        self.assertEqual(set(options[0]), {'id','name','seconds','guide_step'})
        wave, meta = reference.choose(self.info)
        self.check_wave(wave, meta)
        self.assertEqual(meta['id'], sung)
        peak_hz = np.argmax(abs(np.fft.rfft(wave))) / meta['seconds']
        self.assertAlmostEqual(peak_hz, 346, delta=1)
        self.assertEqual(reference.choose(self.info, speech)[1]['id'], speech)
        with self.assertRaisesRegex(ValueError, '停用'):
            reference.choose(self.info, disabled)

    def test_uses_only_clean_audio_and_skips_gaps_across_blocks(self):
        body = np.concatenate([np.zeros(27*SR), phrase(8), np.zeros(5*SR)])
        key, folder = self.clip(body, 'melody', voiced=8)
        sf.write(folder/'source.wav', np.ones(len(body)), SR)  # Deliberately unusable.
        wave, meta = reference.choose(self.info, key)
        self.check_wave(wave, meta)
        self.assertGreaterEqual(meta['start'], 26.98)
        self.assertLessEqual(meta['start'] + meta['seconds'], 35.02)
        (folder/'clean.wav').unlink()
        with self.assertRaisesRegex(ValueError, '无法读取'):
            reference.choose(self.info, key)

    def test_invalid_prompts_and_automatic_fallback(self):
        short, _ = self.clip(phrase(2), 'melody')
        blank, _ = self.clip(np.zeros(8*SR), 'variety')
        noise, _ = self.clip(np.random.default_rng(2).normal(0,.1,8*SR), 'melody')
        gap, _ = self.clip(np.r_[phrase(3), np.zeros(2*SR), phrase(3)], 'melody')
        clipped, _ = self.clip(np.sign(phrase(9)), 'melody')
        damaged, _ = self.clip(np.full(8*SR,np.nan), 'melody')
        good, _ = self.clip(phrase(6))
        self.assertEqual(reference.choose(self.info)[1]['id'], good)
        with self.assertRaisesRegex(ValueError, '太短'):
            reference.choose(self.info, short)
        for key in (blank, noise, gap, clipped, damaged):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, '清晰|无效'):
                reference.choose(self.info, key)

    def test_only_manifest_ids_and_builtin_demo_are_readable(self):
        invalid = {'id': uid(), 'demo':True}
        self.assertFalse(reference.choices(invalid))
        with self.assertRaisesRegex(ValueError, '声音库'):
            reference.choose(invalid)
        key, _ = self.clip(phrase(7))
        with patch.object(reference, '_read', side_effect=AssertionError('unexpected read')):
            for bad in ('../source.wav', 'A'*32, uid(), None):
                with self.assertRaisesRegex(ValueError, '重新选择'):
                    reference.choose(self.info, bad)
            self.info['samples'][0]['id'] = '../outside'
            self.assertFalse(reference.choices(self.info))
            self.info['samples'][0]['id'] = key
            self.info['id'] = '../outside'
            self.assertFalse(reference.choices(self.info))
        demo = {'demo': True, 'id': reference.DEMO_ID}
        wave, meta = reference.choose(demo)
        self.check_wave(wave, meta)
        self.assertEqual(meta['id'], reference.DEMO_ID)
        self.assertLessEqual(meta['start'] + meta['seconds'], 29)


if __name__ == '__main__':
    unittest.main()
