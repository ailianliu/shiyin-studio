"""Offline, bounded-memory stereo vocal isolation for the cover studio.

Mac adaptation: select Apple GPU through the shared device policy.
"""

from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import soundfile as sf

MODEL_PATH = Path(__file__).resolve().parent / "models" / "separation" / "MelBandRoformer_fp16.safetensors"
MODEL_BYTES = 456_479_072
RATE = 44100
WINDOW = 8 * RATE
STRIDE = WINDOW // 4


def _split(input_file, voice, music, predict, progress):
    """Overlap/add four predictions per interior sample. Flush only final samples."""
    length = len(input_file)
    # Leave at least 2 s of context around the real boundaries of the song.
    starts = range(-STRIDE, max(0, length - WINDOW + 2 * STRIDE), STRIDE)
    weights = np.hanning(WINDOW).astype(np.float32)[:, None]
    level = np.zeros_like(weights)
    total = np.zeros((WINDOW, 2), np.float32)
    for index, start in enumerate(starts):
        last = index == len(starts) - 1
        left, right = max(0, -start), max(0, start + WINDOW - length)
        input_file.seek(start + left)
        chunk = input_file.read(WINDOW - left - right, dtype="float32", always_2d=True)
        if not np.isfinite(chunk).all():
            raise ValueError("音频含无效采样值，请换一份录音。")
        if left or right:
            chunk = np.pad(chunk, ((left, right), (0, 0)), mode="reflect")
        estimate = predict(chunk) if chunk.any() else chunk
        if not np.isfinite(estimate).all():
            raise RuntimeError("分离模型输出异常，请检查输入音频。")
        total += weights * estimate
        level += weights
        stop = WINDOW - right if last else STRIDE
        if stop > left:
            vocals = total[left:stop] / level[left:stop]
            voice.write(vocals)
            music.write(chunk[left:stop] - vocals)
        if not last:
            total[:-STRIDE] = total[STRIDE:]
            total[-STRIDE:] = 0
            level[:-STRIDE] = level[STRIDE:]
            level[-STRIDE:] = 0
        progress(0.07 + 0.92 * (index + 1) / len(starts),
                 f"分离人声与伴奏 · 第 {index + 1} / {len(starts)} 段")


def separate(source: Path, vocals: Path, instrumental: Path,
             progress: Callable[[float, str], None]) -> None:
    """Write two sum-preserving, sample-aligned float WAVs at 44.1 kHz."""
    files = [Path(p).resolve() for p in (source, vocals, instrumental)]
    if len(set(files)) < 3:
        raise ValueError("原曲、人声和伴奏文件必须分别保存。")
    if not MODEL_PATH.is_file() or MODEL_PATH.stat().st_size != MODEL_BYTES:
        raise FileNotFoundError("缺少完整的人声分离模型，请检查 models/separation 下的分离权重。")
    progress(0.01, "加载本机人声分离模型")
    import torch
    from devices import device_for
    from vendor.separation.roformer import VocalSeparator

    with ExitStack() as stack:
        track = stack.enter_context(sf.SoundFile(files[0]))
        if track.samplerate != RATE or track.channels != 2 or len(track) == 0:
            raise ValueError("分离需要非空的 44.1 kHz 双声道音频。")
        device = device_for("separation")
        if device == "cpu":
            torch.set_num_threads(min(8, torch.get_num_threads()))
        model = VocalSeparator(MODEL_PATH, device)
        label = {"mps": "Apple GPU · MPS", "cuda": "NVIDIA GPU", "cpu": "CPU"}[device]
        progress(0.07, f"正在用 {label} 分离人声")
        outputs = []
        for path in files[1:]:
            path.parent.mkdir(parents=True, exist_ok=True)
            outputs.append(stack.enter_context(sf.SoundFile(path, "w", RATE, 2, subtype="FLOAT", format="WAV")))
        _split(track, *outputs, model.predict, lambda p, message: progress(p, f"{label} · {message}"))
        # The same process can run RVC or SoulX immediately after separating.
        del model
        if device == "mps":
            torch.mps.empty_cache()
    progress(1.0, "人声和伴奏已分别保存")
