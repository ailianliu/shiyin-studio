"""Mac automatic vocal editing, using synthesized contours and waveforms only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy import signal
import soundfile as sf

from refinement import _auto_levels, _process
from vocal_pitch import plan_auto_pitch
from vocal_shift import shift_notes


def hz(cents):
    return 220*np.exp2(np.asarray(cents)/1200.)


def cents(frequency):
    return 1200*np.log2(frequency/220.)


def tone(frames, rate=40000, pitch=220.):
    return (.2*np.sin(2*np.pi*pitch*np.arange(frames*(rate//100))/rate)).astype('float32')


class AutomaticPitch(unittest.TestCase):
    def test_only_confident_holds_are_tuned(self):
        original = np.full(350, 220., dtype='float32')
        dry = np.full_like(original, hz(30))
        original[100:140] = 0
        original[180:190] = 440.
        result, repair, protected, notes = plan_auto_pitch(dry, original)
        self.assertEqual(notes, 1)
        self.assertFalse(repair.any())
        self.assertEqual(result.dtype, dry.dtype)
        for region in (slice(0, 4), slice(100, 140), slice(180, 190), slice(-4, None)):
            self.assertTrue(protected[region].all())
            np.testing.assert_array_equal(result[region], dry[region])
        self.assertTrue(10 < cents(result[280]) < 18)
        self.assertTrue(np.all(dry == np.float32(hz(30))))
        for guide in (None, original*0, dry*2):
            result, repair, protected, _ = plan_auto_pitch(dry, guide)
            np.testing.assert_array_equal(result, dry)
            self.assertTrue(protected.all())
            self.assertFalse(repair.any())

    def test_amount_limits_and_reference_drift(self):
        guide = np.full(300, 220.)
        for offset in (-30., 30.):
            dry = np.full_like(guide, hz(offset))
            errors = []
            for strength in (0, 25, 45, 100):
                result, *_ = plan_auto_pitch(dry, guide, tune=strength, stability=0, vibrato=100)
                self.assertLessEqual(np.max(np.abs(1200*np.log2(result/dry))), 40.001)
                self.assertGreaterEqual(cents(result[150])*np.sign(offset), -.001)
                errors.append(abs(cents(result[150])))
            self.assertAlmostEqual(errors[0], 30.)
            self.assertTrue(np.all(np.diff(errors) < 0))
        close = np.full_like(guide, hz(-2.))
        np.testing.assert_allclose(plan_auto_pitch(close, guide)[0], close)
        glide = hz(np.linspace(-27, 27, len(guide)))
        shared = plan_auto_pitch(glide, glide, tune=0, stability=100, vibrato=100)[0]
        stray = plan_auto_pitch(glide, guide, tune=0, stability=100, vibrato=100)[0]
        np.testing.assert_allclose(cents(shared), cents(glide), atol=.05)
        self.assertLess(np.std(cents(stray[30:-30])), 1.)

    def test_slide_short_note_and_unconfirmed_jump_survive(self):
        for pitch in (hz(np.linspace(0, 500, 250)), hz(np.full(14, 29.)), np.zeros(100)):
            result, repairs, *_ = plan_auto_pitch(pitch, pitch)
            np.testing.assert_allclose(result, pitch)
            self.assertFalse(repairs.any())
        dry = np.full(200, 220.)
        dry[50:53] *= 2
        guide = np.full_like(dry, 220.)
        missing = guide.copy()
        missing[50:53] = 0
        for ref in (missing, dry, None):
            self.assertFalse(plan_auto_pitch(dry, ref)[1].any())
        result, repairs, *_ = plan_auto_pitch(dry, guide)
        np.testing.assert_array_equal(repairs, dry != guide)
        np.testing.assert_allclose(result, guide)
        self.assertFalse(plan_auto_pitch(dry, guide, repair=False)[1].any())

    def test_rendered_waveform_preserves_vibrato(self):
        vibrato = 22*np.sin(2*np.pi*5.5*np.arange(400)/100)
        dry, guide = hz(vibrato + 30), hz(vibrato)
        target, _, protected, _ = plan_auto_pitch(dry, guide)
        freq = np.interp(np.arange(160000), np.arange(400)*400, dry)
        x = .25*np.sin(2*np.pi*np.cumsum(freq)/40000)
        y, edited = shift_notes(x, 40000, dry, target, protected)
        self.assertGreater(edited.sum(), 350)
        self.assertEqual(len(y), len(x))
        self.assertLess(np.max(np.abs(np.diff(y))), .025)
        phase = np.unwrap(np.angle(signal.hilbert(y)))
        measured = np.diff(phase)*40000/(2*np.pi)
        contour = cents(measured[:399*400].reshape(-1, 400).mean(1))[50:350]
        self.assertTrue(10 < contour.mean() < 18)
        self.assertAlmostEqual(np.std(contour)*np.sqrt(2), 22., delta=1.5)


class AutomaticDynamics(unittest.TestCase):
    def test_shared_accent_is_retained(self):
        dry = tone(240)
        phrase = slice(90*400, 120*400)
        dry[phrase] *= .24
        pitch = np.full(240, 220.)
        def balance(reference, guide):
            return _auto_levels(dry, reference, 40000, pitch, guide, 35, 0, slice(None))
        shared, mild = balance(dry*.5, pitch)
        corrected, stronger = balance(tone(240), pitch)
        protected, _ = balance(tone(240), pitch*0)
        self.assertLess(np.std(dry[phrase]), np.std(shared[phrase]))
        self.assertLess(np.std(shared[phrase]), np.std(corrected[phrase]))
        self.assertLess(mild['level_peak_db'], .35*stronger['level_peak_db'])
        self.assertLessEqual(stronger['level_peak_db'], 1.62)
        np.testing.assert_array_equal(protected, dry)

    def test_breath_is_softened_only_in_a_real_gap(self):
        dry, pitch = tone(230), np.full(230, 220.)
        dry[50*400:135*400] = 0
        pitch[50:135] = 0
        rng = np.random.default_rng(34)
        band = signal.butter(3, [400, 3900], btype='bandpass', fs=40000, output='sos')
        noise = signal.sosfilt(band, rng.normal(size=40*400))
        dry[70*400:110*400] = noise*(.016/np.std(noise))
        same, report = _auto_levels(dry, dry, 40000, pitch, pitch, 0, 22, slice(None))
        self.assertAlmostEqual(report['breath_seconds'], .4, delta=.04)
        centre = slice(80*400, 100*400)
        ratio = np.std(same[centre])/np.std(dry[centre])
        self.assertTrue(.9 < ratio < 1.)
        other, _ = _auto_levels(dry, tone(230), 40000, pitch, np.full(230, 220.),
                                0, 100, slice(None))
        np.testing.assert_array_equal(other, dry)

    def test_dual_track_render_octave_report_and_bypass(self):
        class Predictor:
            def __init__(self):
                self.pitch = iter((hz(30.), 110.))

            def infer_from_audio(self, samples):
                return np.full(len(samples)//160, next(self.pitch), dtype='float32')

        with TemporaryDirectory() as temp:
            base = Path(temp)
            sf.write(base/'source.wav', tone(300, pitch=hz(30.))[:-87], 40000, subtype='PCM_24')
            sf.write(base/'guide.wav', tone(300, 44100, 110.), 44100, subtype='PCM_24')
            dry = sf.read(base/'source.wav')[0]
            settings = dict(preset='auto', tune=45, stability=40, vibrato=98, level=35,
                            breath=22, repair=True)
            def process():
                with sf.SoundFile(base/'source.wav') as track, sf.SoundFile(base/'guide.wav') as ref:
                    report = _process(track, ref, base/'output.wav', settings, {'octave':1},
                                      lambda *_:None, 0, Predictor())
                return sf.read(base/'output.wav')[0], report
            edited, report = process()
            self.assertEqual(edited.shape, dry.shape)
            self.assertTrue(np.isfinite(edited).all())
            self.assertEqual(report['detected_notes'], 1)
            self.assertGreater(report['protected_seconds'], 0)
            self.assertGreater(report['tuned_seconds'], 2.6)
            settings.update(tune=0, stability=0, vibrato=100, level=0, breath=0, repair=False)
            np.testing.assert_array_equal(process()[0], dry)
            settings['preset'] = 'studio'
            self.assertNotIn('detected_notes', process()[1])
