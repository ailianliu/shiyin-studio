import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from mixing import normalize
from sample_quality import SR, analyze, pitch_report


class ScreeningTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "input.wav"
        self.seen = set()
        self.t = np.arange(4*SR)/SR
        self.voice = .25*np.sin(2*np.pi*(220+self.t**2)*self.t)
        self.noise = .03*np.random.default_rng(33).normal(size=len(self.t))
        self.silence = np.zeros_like(self.t)

    def screen(self, audio, filename="cleaned.wav"):
        sf.write(self.source, audio, SR, subtype="FLOAT")
        path = self.root / filename
        events = []
        before = self.seen.copy()
        result = analyze(self.source, path, self.seen, lambda p, _: events.append(p))
        json.dumps(result, allow_nan=False)
        self.assertEqual(events, sorted(events))
        self.assertEqual(events[-1], 1.)
        self.assertEqual(self.seen-before, set(result["fingerprints"]))
        self.assertEqual(len(result["pitches"]), 128)
        self.assertAlmostEqual(sum(result["pitches"]), result["voiced"])
        self.assertLessEqual(result["voiced"], result["usable"])
        self.assertLessEqual(result["usable"], result["duration"])
        self.assertEqual(path.is_file(), result["usable"] > 0)
        if path.is_file():
            info = sf.info(path)
            self.assertEqual((info.samplerate, info.channels), (40000, 1))
            self.assertAlmostEqual(info.duration, result["usable"])
        return result

    def test_demo_and_repeated_import(self):
        source = Path(__file__).resolve().parents[1] / "demo" / "vocals.wav"
        normalize(source, self.source, SR, 1)
        demo, _ = sf.read(self.source)
        result = self.screen(demo)
        self.assertGreater(result["voiced"], 22.)
        self.assertGreater(result["pitches"][62], 4.)
        self.assertTrue(result["fingerprints"])
        for i, other in enumerate((demo, np.r_[np.zeros(1731), demo], demo[22061:-203])):
            skipped = self.screen(other, f"skipped{i}.wav")
            self.assertEqual(skipped["usable"], 0.)
            self.assertIn("重复", "".join(skipped["issues"]))
        extra = self.screen(np.r_[demo, self.silence, self.voice], "partial.wav")
        self.assertAlmostEqual(extra["voiced"], 4., delta=.3)

    def test_noise_clipping_and_silence(self):
        clipped = np.clip(self.voice * 9, -1, 1)
        buzz = .08*np.sin(2*np.pi*60*self.t)
        for audio, reason in ((self.silence, "静音"), (self.noise, "噪声"),
                              (clipped, "削波"), (buzz, "嗡声")):
            with self.subTest(reason=reason):
                result = self.screen(audio)
                self.assertEqual(result["usable"], 0.)
                self.assertIn(reason, "".join(result["issues"]))
                self.assertFalse(self.seen)
        joined = self.screen(np.r_[self.noise, self.silence, clipped, self.voice*.004])
        self.assertAlmostEqual(joined["usable"], 4., delta=.2)
        self.assertGreater(joined["voiced"], 3.7)

    def test_quiet_held_note_and_new_take(self):
        tone = .001*np.sin(2*np.pi*220*self.t)
        result = self.screen(tone)
        self.assertGreater(result["pitches"][57], 3.9)
        y, _ = sf.read(self.root / "cleaned.wav")
        self.assertGreater(np.max(np.abs(y)), .1)
        # Same pitch, different natural recording variation.
        new = self.screen(tone + self.noise*.0003, "new.wav")
        self.assertGreater(new["pitches"][57], 3.9)

    def test_fade_across_short_final_block(self):
        for i, tail in enumerate((1, 40, 199, 200)):
            self.seen.clear()
            t = np.arange(10*SR + tail)/SR
            tone = .2*np.cos(2*np.pi*523*t)
            name = f"tail{i}.wav"
            result = self.screen(tone, name)
            self.assertAlmostEqual(result["usable"], len(t)/SR)
            y, _ = sf.read(self.root / name)
            self.assertEqual(y[-1], 0)
            expected = .92*np.cos(2*np.pi*523*t[-200:]) * np.cos(np.linspace(0, np.pi/2, 200))**2
            np.testing.assert_allclose(y[-200:], expected, atol=1e-6)

    def test_intra_file_duplicates(self):
        result = self.screen(np.tile(self.voice, 2))
        self.assertAlmostEqual(result["voiced"], 4., delta=.25)
        self.assertIn("重复", "".join(result["issues"]))
        tone = .2*np.sin(2*np.pi*220*self.t)
        result = self.screen(np.r_[tone, self.silence, tone], "tone.wav")
        self.assertAlmostEqual(result["voiced"], 4., delta=.25)

    def test_register_report(self):
        hist = np.zeros(128)
        report = pitch_report(hist)
        self.assertEqual(report["low_note"], "—")
        self.assertTrue(report["tips"])
        hist[[24, 57, 60, 69, 100]] = [.02, 15., 60., 25., .02]
        report = pitch_report(hist)
        json.dumps(report)
        self.assertEqual((report["low_note"], report["high_note"]), ("A3", "A4"))
        self.assertAlmostEqual(sum(b["seconds"] for b in report["bands"]), hist.sum())
        self.assertTrue(report["tips"])


if __name__ == "__main__":
    unittest.main()
