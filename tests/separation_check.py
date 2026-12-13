"""Run with the local studio Python. Supply --model to include GPU inference."""
import argparse
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from separation import RATE, STRIDE, WINDOW, _split, separate


def check_alignment(work):
    # Cover small clips, transitions between overlap configurations and a
    # partial final window. A known mask makes seam errors observable.
    source, voice, music = [work / name for name in ("source.wav", "v.wav", "m.wav")]
    rng = np.random.default_rng(823)
    for n in (1, 178, STRIDE, STRIDE * 2, STRIDE * 2 + 1, WINDOW, WINDOW * 3 + 31):
        data = rng.uniform(-0.85, 0.85, size=(n, 2)).astype(np.float32)
        sf.write(source, data, RATE, subtype="FLOAT")
        with (sf.SoundFile(source) as f, sf.SoundFile(voice, "w", RATE, 2, subtype="FLOAT") as v,
              sf.SoundFile(music, "w", RATE, 2, subtype="FLOAT") as m):
            _split(f, v, m, lambda x: x * 0.25, lambda *_: None)
        for path, gain in ((voice, 0.25), (music, 0.75)):
            samples, hz = sf.read(path, dtype="float32")
            assert hz == RATE and samples.shape == data.shape
            np.testing.assert_allclose(samples, data * gain, rtol=0, atol=3e-7)
    print("Sample alignment and overlap/add tests passed.")


def check_model(work):
    import torch
    demo = ROOT / "demo"
    song = demo / "song.wav"
    voice, music = work / "v.wav", work / "m.wav"
    percentages = []
    started = time.monotonic()
    separate(song, voice, music, lambda percent, text: percentages.append(percent))
    assert percentages == sorted(percentages) and percentages[-1] == 1.0
    print(f"Elapsed {time.monotonic() - started:.2f}s. CUDA available: {torch.cuda.is_available()}")
    audio, _ = sf.read(song)
    tracks = []
    for path, name in ((voice, "vocals"), (music, "music")):
        reference, _ = sf.read(demo / (name + ".wav"))
        estimate, hz = sf.read(path)
        assert hz == RATE and estimate.shape == reference.shape
        tracks.append(estimate)
        sdr = 10 * np.log10(np.mean(reference ** 2) / np.mean((reference - estimate) ** 2))
        print(f"Demo {name} SDR {sdr:.2f} dB")
        assert sdr > 8, "Separation differs significantly from the studio demo stems."
    np.testing.assert_allclose(sum(tracks), audio, rtol=0, atol=2e-7)
    print("Model test passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        check_alignment(work)
        if args.model:
            check_model(work)
