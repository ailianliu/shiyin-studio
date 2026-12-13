"""Offline DSP checks using only synthetic audio. Run with unittest discover."""

from pathlib import Path
import subprocess
import tempfile
import unittest

import imageio_ffmpeg
import numpy as np
import soundfile as sf

from mixing import duration, mix, normalize


class MixTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="翻唱试听 ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.voice = self.root / "我的声音.wav"
        self.music = self.root / "伴奏.wav"
        self.out = self.root / "合成歌曲.wav"

    def test_recording(self):
        t = np.arange(48000) / 48000
        source = 0.3 * np.sin(2 * np.pi * 440 * t)
        sf.write(str(self.voice), source, 48000)
        # A pipe produces a WebM recording without a duration header.
        recording = self.root / "麦克风.webm"
        encoded = subprocess.check_output([
            imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", str(self.voice),
            "-c:a", "libopus", "-f", "webm", "pipe:1",
        ])
        recording.write_bytes(encoded)
        self.assertAlmostEqual(duration(recording), 1, delta=.02)
        normalize(recording, self.out, rate=40000, channels=1)
        y, sr = sf.read(str(self.out))
        self.assertEqual(sr, 40000)
        self.assertEqual(y.ndim, 1)
        self.assertAlmostEqual(len(y) / sr, 1, delta=.02)
        self.assertAlmostEqual(np.std(y), np.std(source), delta=.01)

    def test_balance_format_and_gain(self):
        # The voice starts 20 dB below the backing, with a different sample rate.
        sf.write(str(self.voice), .04 * np.sin(2*np.pi * 440 * np.arange(40000) / 40000), 40000)
        sf.write(str(self.music), .4 * np.sin(2*np.pi * 660 * np.arange(44100) / 44100), 44100)
        events = []
        mix(self.voice, self.music, self.out, reverb=0, progress=lambda f, _: events.append(f))
        self.assertEqual(events, sorted(events))
        self.assertEqual(events[-1], 1.0)
        self.assertEqual(sf.info(str(self.out)).subtype, "PCM_24")
        y, sr = sf.read(str(self.out))
        self.assertEqual((sr, y.shape), (44100, (44100, 2)))

        def ratio(samples):
            spec = np.abs(np.fft.rfft(samples[:, 0]))
            return 20*np.log10(spec[440]/spec[660])

        self.assertAlmostEqual(ratio(y), 0, delta=1)
        mix(self.voice, self.music, self.out, reverb=0, vocal_db=-6)
        quieter, _ = sf.read(str(self.out))
        self.assertAlmostEqual(ratio(quieter) - ratio(y), -6, delta=.02)
        encoded = self.out.with_suffix(".mp3")
        mix(self.voice, self.music, encoded)
        self.assertAlmostEqual(duration(encoded), 1, delta=.05)
        self.assertGreater(encoded.stat().st_size, 38000)

    def test_offset_and_reverb_across_block(self):
        sr = 44100
        x = np.zeros(6 * sr + 2000)
        x[6*sr - 20] = .8
        sf.write(str(self.voice), x, sr)
        sf.write(str(self.music), np.zeros(7 * sr + 16), sr)
        for ms in (-120, 0, 40):
            mix(self.voice, self.music, self.out, delay_ms=ms, reverb=0)
            y, _ = sf.read(str(self.out))
            self.assertEqual(len(y), 7 * sr + 16)
            self.assertEqual(np.argmax(y[:, 0]), 6 * sr - 20 + round(ms * sr / 1000))
        mix(self.voice, self.music, self.out, reverb=60)
        y, _ = sf.read(str(self.out))
        self.assertGreater(np.abs(y[6*sr:]).max(), .001)
        self.assertFalse(np.array_equal(y[:, 0], y[:, 1]))

    def test_silence_and_headroom(self):
        x = np.zeros(50000)
        sf.write(str(self.voice), x, 44100)
        sf.write(str(self.music), x, 44100)
        mix(self.voice, self.music, self.out)
        y, _ = sf.read(str(self.out))
        self.assertTrue(np.all(y == 0))
        x[1::3000] = 1
        sf.write(str(self.voice), x, 44100)
        sf.write(str(self.music), x, 44100)
        mix(self.voice, self.music, self.out, vocal_db=18, music_db=18)
        y, _ = sf.read(str(self.out))
        self.assertLess(np.abs(y).max(), .84)
        self.assertGreater(np.abs(y).max(), .7)

    def test_failed_decode_does_not_overwrite(self):
        self.out.write_bytes(b"existing")
        self.voice.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            normalize(self.voice, self.out)
        self.assertEqual(self.out.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
