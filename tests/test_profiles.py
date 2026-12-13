from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from library import read, uid
import profiles
import studio


class VoiceBankTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.info = profiles.new_profile('测试清唱')
        self.root = self.work / 'voices' / self.info['id']
        voices = patch.object(profiles, 'VOICES', self.root.parent)
        voices.start()
        self.addCleanup(voices.stop)

    def clip(self, seconds):
        row = dict(id=uid(), usable=seconds, voiced=seconds, enabled=True,
                   digest='private', pitches=[0] * 128)
        row['pitches'][60] = seconds
        self.info['samples'].append(row)
        return row

    def version(self, rows, parent=None):
        number = len(self.info['versions']) + 1
        item = dict(id=uid(), number=number, parent=parent, total_epochs=15 * number,
                    sample_ids=[row['id'] for row in rows], duration=sum(r['usable'] for r in rows))
        self.info['versions'].insert(0, item)
        path = self.root / 'versions' / item['id']
        path.mkdir(parents=True)
        (path / 'voice.safetensors').touch()
        profiles.activate(self.info, item['id'])
        return item['id']

    def test_short_take_survives_failed_first_train(self):
        rate = profiles.RATE
        t = np.arange(5 * rate) / rate
        src = self.work / 'first.wav'
        sf.write(src, .23 * np.sin(2*np.pi*(210+t**2)*t), rate)
        jid = uid()
        opts = dict(name='临时清唱', mode='train', epochs=15)
        with self.assertRaisesRegex(ValueError, '15 秒'):
            profiles.process(opts, [src], self.work, jid, lambda *_: None)
        saved = read(self.root.parent / jid / 'info.json')
        self.assertEqual(saved['last_import']['job_id'], jid)
        self.assertEqual(len(saved['samples']), 1)
        self.assertFalse(saved['versions'])
        self.assertTrue((self.root.parent/jid/'samples'/saved['samples'][0]['id']/'clean.wav').is_file())

    def test_reference_excluded_and_locked(self):
        rate = profiles.RATE
        rows = [self.clip(4), self.clip(30)]
        for row in rows:
            folder = self.root / 'samples' / row['id']
            folder.mkdir(parents=True)
            samples = np.full(row['usable'] * rate, .3, dtype='float32')
            samples[:4*rate] = -.5
            sf.write(folder/'clean.wav', samples, rate)
        ref, audio = profiles.prepare_reference(self.info, rows, self.work)
        self.assertTrue(ref['held_out'])
        self.assertEqual(sf.info(audio).duration, 8)
        self.assertLess(sf.read(audio)[0].max(), 0)
        self.info['reference'] = ref
        audio.replace(self.root / 'reference.wav')
        paths, used, seconds, _ = profiles.training_paths(self.info, rows, ref, self.work)
        self.assertEqual(used, [rows[1]['id']])
        self.assertEqual(seconds, 26)
        self.assertGreater(sf.read(paths[0])[0].min(), 0)
        self.assertEqual(profiles.view(self.info)['trainable'], 26)
        self.assertEqual(profiles.prepare_reference(self.info, rows[1:], self.work)[0], ref)

    def test_rollback_and_inherited_exclusions(self):
        first, extra = self.clip(30), self.clip(20)
        v1 = self.version([first])
        v2 = self.version([first, extra], parent=1)
        profiles.activate(self.info, v1)
        saved = read(self.root/'info.json')
        self.assertEqual((saved['epochs'], saved['duration']), (15, 30))
        view = profiles.view(saved)
        self.assertEqual(view['new_count'], 1)
        self.assertNotIn('digest', view['samples'][0])
        self.assertNotIn('pitches', view['samples'][0])
        self.assertNotIn('sample_ids', view['versions'][0])
        profiles.include(self.info, first['id'], False)
        self.version([extra], parent=1)
        self.assertEqual(profiles.view(self.info)['excluded_trained'], 1)
        self.version([extra])
        self.assertEqual(profiles.view(self.info)['excluded_trained'], 0)
        profiles.activate(self.info, v2)
        self.assertEqual(profiles.get_version(self.info)['number'], 2)
        with self.assertRaises(ValueError):
            profiles.activate(self.info, uid())
        self.assertEqual(read(self.root/'info.json')['current'], v2)

    def test_stale_selection_does_not_start_a_different_version(self):
        self.version([self.clip(20)])
        opts = dict(profile=self.info['id'], mode='train', base=uid())
        with self.assertRaisesRegex(ValueError, '已切换'):
            profiles.process(opts, [], self.work, uid(), lambda *_: None)

    def test_listening_route_never_falls_back_to_nonverbal_probe(self):
        version = self.version([self.clip(20)])
        folder = self.root/'versions'/version
        (folder/'preview.wav').write_bytes(b'legacy-probe')
        with patch.object(studio, 'VOICES', self.root.parent):
            self.assertFalse(profiles.view(self.info)['versions'][0]['resynthesis'])
            with self.assertRaises(studio.HTTPException):
                studio.recording(self.info['id'], 'preview', version)
            (folder/'resynthesis.wav').write_bytes(b'render')
            self.assertTrue(profiles.view(self.info)['versions'][0]['resynthesis'])
            response = studio.recording(self.info['id'], 'preview', version)
            self.assertEqual(Path(response.path), folder/'resynthesis.wav')
            with self.assertRaises(studio.HTTPException):
                studio.recording(self.info['id'], 'preview', uid())
            (folder/'saturation.json').write_text('{}')
            self.assertTrue(profiles.view(self.info)['versions'][0]['distorted'])
            with self.assertRaisesRegex(ValueError, '失真'):
                profiles.train_version(self.info, {'training':'resume'}, self.work, uid(), lambda *_:None)

    def test_preview_passes_fixed_recording_at_original_pitch_and_keeps_previous_on_failure(self):
        folder = self.root/'versions'/self.version([self.clip(20)])
        reference = self.root/'reference.wav'
        t = np.arange(profiles.RATE) / profiles.RATE
        sf.write(reference, .18*np.sin(2*np.pi*200*t), profiles.RATE)
        def render(src, model, output, octave, blend, progress):
            self.assertEqual((src, model, octave, blend), (reference, folder/'voice.safetensors', 0, .45))
            sf.write(output, .45*np.sin(2*np.pi*400*t), profiles.RATE)
        with patch('voice.convert', side_effect=render):
            target = profiles.resynthesize(folder, reference, lambda *_:None)
        expected = target.read_bytes()
        raw, rendered = sf.read(reference)[0], sf.read(target)[0]
        self.assertFalse(np.allclose(raw, rendered))
        self.assertAlmostEqual(np.linalg.norm(rendered)/np.linalg.norm(raw), 1, places=4)
        with patch('voice.convert', side_effect=RuntimeError('interrupted')):
            with self.assertRaises(RuntimeError):
                profiles.resynthesize(folder, reference, lambda *_:None)
        self.assertEqual(target.read_bytes(), expected)

    def recorded(self, step, seconds, pitch, value):
        row = self.clip(seconds)
        row['guide_step'] = step
        row['pitches'] = [0] * 128
        row['pitches'][pitch] = seconds
        folder = self.root / 'samples' / row['id']
        folder.mkdir(parents=True)
        sf.write(folder/'clean.wav', np.full(round(seconds*profiles.RATE), value),
                 profiles.RATE, subtype='FLOAT')
        return row

    def test_guide_validation(self):
        self.assertEqual(profiles.guide_labels(None, 2), ['free', 'free'])
        for value in ('sing', 'foo', '', 123):
            with self.assertRaises(studio.ValidationError):
                studio.Settings(mode='ingest', guide_steps=[value])
        for labels in ([], ['free', 'speech']):
            with self.assertRaises(studio.HTTPException) as error:
                studio.start(studio.Settings(mode='train', name='测试', guide_steps=labels), [object()])
            self.assertEqual(error.exception.status_code, 400)

    def test_guide_pitch_ignores_speech_and_updates_on_edit(self):
        spoken = self.recorded('speech', 10, 45, -.2)
        free = self.recorded('free', 5, 60, .25)
        song = self.recorded('variety', 3, 70, .3)
        profiles.save(self.info, analyze=True)
        def check(source, seconds):
            view = profiles.view(read(self.root/'info.json'))
            self.assertEqual(view['report']['source'], source)
            self.assertEqual(sum(b['seconds'] for b in view['report']['bands']), seconds)
        check('singing', 3)
        profiles.include(self.info, song['id'], False)
        check('free', 5)
        profiles.label(self.info, free['id'], 'speech')
        check('none', 0)
        profiles.label(self.info, spoken['id'], 'melody')
        check('singing', 10)

    def test_skips_do_not_shift_labels(self):
        t = np.arange(profiles.RATE * 3) / profiles.RATE
        a, b = self.work/'a.wav', self.work/'b.wav'
        sf.write(a, .23 * np.sin(2*np.pi*(210+t**2)*t), profiles.RATE)
        sf.write(b, .19 * np.sin(2*np.pi*(410+t**2)*t), profiles.RATE)
        opts = dict(name='测试清唱', mode='ingest', names=['一', '重复', '二'],
                    guide_steps=['speech','melody','variety'])
        result = profiles.process(opts, [a,a,b], self.work, uid(), lambda *_: None)
        saved = read(self.root.parent / result['profile'] / 'info.json')
        self.assertEqual([(s['name'], s['guide_step']) for s in profiles.view(saved)['samples']],
                         [('一', 'speech'), ('二', 'variety')])

    def test_reference_prioritizes_singing_and_unchanged_after_relabel(self):
        speech = self.recorded('speech', 30, 45, -.7)
        free = self.recorded('free', 12, 60, -.3)
        del free['guide_step']  # Legacy recording
        song = self.recorded('melody', 2, 76, .6)
        other = self.recorded('variety', 2, 72, .4)
        rows = self.info['samples']
        ref, audio = profiles.prepare_reference(self.info, rows, self.work)
        self.assertEqual(ref['octave'], 1)
        self.assertEqual(ref['cuts'], {song['id']:2*profiles.RATE, other['id']:2*profiles.RATE,
                                       free['id']:4*profiles.RATE})
        sound = sf.read(audio)[0]
        np.testing.assert_allclose(sound[::profiles.RATE], [.6,.6,.4,.4,-.3,-.3,-.3,-.3], atol=1e-6)
        self.info['reference'] = ref
        locked = audio.replace(self.root/'reference.wav')
        profiles.include(self.info, speech['id'], False)
        self.assertEqual(profiles.view(self.info)['samples'][1]['guide_step'], 'free')
        with patch.multiple(studio, VOICES=self.root.parent, child=None):
            updated = studio.label_recording(self.info['id'], speech['id'], 'melody')
            self.assertEqual(updated['samples'][0]['guide_step'], 'melody')
            self.assertFalse(updated['samples'][0]['enabled'])
            self.assertEqual(updated['samples'][2]['for_training'], 0)
            self.assertEqual(updated['new_count'], 1)
            with self.assertRaises(studio.HTTPException):
                studio.label_recording(self.info['id'], uid(), 'speech')
            with patch.object(studio, 'child', SimpleNamespace(poll=lambda:None)):
                with self.assertRaises(studio.HTTPException) as error:
                    studio.label_recording(self.info['id'], free['id'], 'speech')
                self.assertEqual(error.exception.status_code, 409)
        saved = read(self.root/'info.json')
        self.assertEqual(saved['samples'][0]['guide_step'], 'melody')
        self.assertEqual(profiles.prepare_reference(saved, [], self.work), (ref, locked))

    def test_tiny_singing_falls_back_and_short_corpus_has_no_holdout(self):
        self.recorded('speech', 15, 50, -.3)
        self.recorded('variety', 1, 79, .4)
        ref, audio = profiles.prepare_reference(self.info, self.info['samples'], self.work)
        self.assertEqual(ref['octave'], -1)
        self.assertEqual(ref['cuts'], {})
        self.assertFalse(ref['held_out'])
        self.assertEqual(sf.info(audio).duration, 8)
        self.assertGreater(sf.read(audio)[0][0], 0)
