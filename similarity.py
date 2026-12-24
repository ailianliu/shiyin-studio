"""Local CAM++ timbre comparison for alternate takes of the same melody."""
from functools import lru_cache
import hashlib
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

MODEL_PATH = Path(__file__).resolve().parent / "models" / "similarity" / "campplus_cn_common.bin"
MODEL_SHA256 = "3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8"
RATE = 16000


@lru_cache(maxsize=1)
def _model():
    import torch
    from vendor.similarity.campplus import CAMPlus

    with MODEL_PATH.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("音色比较模型不完整，请运行 setup_similarity.ps1 修复。")
        f.seek(0)
        return CAMPlus(torch.load(f, map_location="cpu", weights_only=True))


def _samples(path):
    with sf.SoundFile(path) as f:
        if len(f) < f.samplerate:
            raise ValueError("音色比较至少需要 1 秒的有效人声。")
        # Keep memory and comparison time bounded even for a long recording.
        chunks = math.ceil(len(f) / (20 * f.samplerate))
        for index in np.linspace(0, chunks - 1, min(chunks, 6), dtype=int):
            first = int(index) * len(f) // chunks
            last = (int(index) + 1) * len(f) // chunks
            f.seek(first)
            mono = f.read(last - first, dtype="float32", always_2d=True).mean(axis=1)
            if not np.isfinite(mono).all():
                raise ValueError("录音含有无效采样值，无法比较音色。")
            mono -= mono.mean()
            divisor = math.gcd(RATE, f.samplerate)
            mono = resample_poly(mono, RATE // divisor, f.samplerate // divisor)
            # Remove long pauses and silent edges. Keep 100 ms around activity.
            blocks = mono[:len(mono) // 320 * 320].reshape(-1, 320)
            rms = np.sqrt(np.mean(blocks ** 2, axis=1))
            active = rms > max(1e-5, 0.018 * np.percentile(rms, 95))
            if active.sum() < 50:
                continue
            keep = np.convolve(active.astype(np.int8), np.ones(11, np.int8), "same") > 0
            clip = blocks[keep].reshape(-1)
            yield clip * (0.85 / float(np.max(np.abs(clip))))


def _unit(values):
    length = math.hypot(*values)
    if length == 0 or not math.isfinite(length):
        raise ValueError("音色特征无效，无法比较。")
    return [float(x) / length for x in values]


def embedding_samples(mono, rate):
    """Embed an already activity-trimmed phrase without intermediate files."""
    import torch

    x = np.asarray(mono, dtype=np.float32)
    if x.ndim != 1 or len(x) < rate or not np.isfinite(x).all():
        raise ValueError("缺少可比较的人声片段。")
    x = resample_poly(x-x.mean(), RATE, rate)
    peak = float(np.max(np.abs(x)))
    if peak < 1e-6:
        raise ValueError("人声片段太安静。")
    return _unit(_model()(torch.from_numpy(x * (.85/peak))).tolist())


def embedding(path: Path) -> list[float]:
    """Return a 192-dimensional unit vector. No audio or vectors are saved."""
    import torch

    vectors = []
    for clip in _samples(path):
        result = _model()(torch.from_numpy(clip).float())
        vectors.append(_unit(result.tolist()))
    if not vectors:
        raise ValueError("录音过短或过于安静，无法比较音色。请使用清晰的独唱或说话录音。")
    return _unit(np.mean(vectors, axis=0))


def score(left: list[float], right: list[float]) -> float:
    """Cosine similarity in [-1, 1], not a calibrated percentage."""
    if len(left) != len(right):
        raise ValueError("无法比较不同维度的音色特征。")
    cosine = math.fsum(a * b for a, b in zip(_unit(left), _unit(right)))
    return min(1.0, max(-1.0, cosine))
