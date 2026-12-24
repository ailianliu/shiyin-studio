"""Offline audio decoding and stereo mixdown. All positions are in sample frames."""

from __future__ import annotations

from contextlib import nullcontext
import math
import os
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg
import numpy as np
from scipy import ndimage, signal
import soundfile as sf


_SR = 44100
_BLOCK = 6 * _SR
_MAX_SECONDS = 3600
_HOP = _SR // 100                       # 10 ms limiter control points
_FFLAGS = ["-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _decode(source, *args):
    # Local, single-file formats only. Disable playlists and remote protocols.
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), *_FFLAGS, "-protocol_whitelist", "file",
           "-format_whitelist",
           "wav,mp3,flac,ogg,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,aac,asf,"
           "aiff,ape,wavpack,wv,amr,ac3,avi,flv,mpeg,mpegts,caf,au,dsf,tta",
           "-i", str(Path(source).resolve()), "-map", "0:a:0", "-vn", "-sn",
           "-dn", "-map_metadata", "-1", "-t", str(_MAX_SECONDS + 1), *args]
    result = subprocess.run(cmd, capture_output=True, creationflags=_NO_WINDOW)
    if result.returncode:
        raise ValueError(f"无法读取音频「{Path(source).name}」，请检查文件和磁盘空间，"
                         "或换用 WAV、MP3、FLAC、M4A 或 WebM。")
    return result.stdout


def _validate(seconds):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("没有读到有效音频，请重新录音或更换文件。")
    if seconds > _MAX_SECONDS:
        raise ValueError("单个文件最长支持 60 分钟，请分段导入。")
    return seconds


def duration(path: Path) -> float:
    """Length in seconds, including recordings with no container duration field."""
    try:
        seconds = sf.info(str(path)).duration
    except RuntimeError:
        # Count decoded samples, including files whose first packet has a time offset.
        result = _decode(path, "-af", "asetpts=N/SR/TB", "-progress", "pipe:1", "-f", "null", "-")
        seconds = 0
        for line in result.splitlines():
            if line.startswith(b"out_time_us=") and line[12:].isdigit():
                seconds = int(line[12:]) / 1_000_000
    return _validate(seconds)


def normalize(source: Path, output: Path, rate=44100, channels=2):
    """Decode/resample to a float WAV. Does not apply a gain or loudness target."""
    if not 8000 <= rate <= 96000 or channels not in (1, 2):
        raise ValueError("请使用 8–96 kHz 的单声道或双声道音频。")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "decoded.wav"
        _decode(source, "-ac", str(channels), "-af",
                f"aresample={rate}:filter_size=64:cutoff=0.96", "-c:a", "pcm_f32le",
                "-rf64", "auto", str(dest))
        duration(dest)
        dest.replace(output)
    return output


def _prepare(source, temp, preserve_mono=False):
    try:
        info = sf.info(str(source))
    except RuntimeError:
        info = None
    if info and info.format in ("WAV", "WAVEX", "RF64") and info.samplerate == _SR and info.channels <= 2:
        _validate(info.duration)
        return source
    return normalize(source, temp, channels=1 if preserve_mono and info and info.channels == 1 else 2)


def _blocks(track, frames, offset=0):
    """Yield stereo frames aligned to the backing track, zero-padding out of range."""
    track.seek(min(max(0, -offset), len(track)))
    for start in range(0, frames, _BLOCK):
        n = min(frames - start, _BLOCK)
        lead = min(n, max(0, offset - start))
        samples = np.zeros((n, 2), dtype=np.float32)
        if lead < n:
            data = track.read(n - lead, dtype="float32", always_2d=True)
            if not np.isfinite(data).all() or (data.size and np.max(np.abs(data)) > 100):
                raise ValueError("音轨包含损坏的采样点，请重新导出音频。")
            samples[lead:lead + len(data)] = data
        yield samples


def _k_weighting():
    # Two biquads for BS.1770 K-weighting at our fixed sample rate.
    k = math.tan(math.pi * 1681.97445 / _SR)
    q = 0.707175237
    vh = 10 ** (3.99984385 / 20)
    vb = vh ** 0.499666774
    a = 1 + k/q + k*k
    shelf = [(vh + vb*k/q + k*k)/a, 2*(k*k - vh)/a, (vh - vb*k/q + k*k)/a,
             1, 2*(k*k - 1)/a, (1 - k/q + k*k)/a]
    k = math.tan(math.pi * 38.13547 / _SR)
    q = 0.500327
    a = 1 + k/q + k*k
    return np.array([shelf, [1, -2, 1, 1, 2*(k*k - 1)/a, (1 - k/q + k*k)/a]])


def _gain(blocks, target, adjust):
    """Gated loudness, excluding instrumental breaks and very low background noise."""
    sos = _k_weighting()
    state = np.zeros((2, 2, 2))
    energies = []
    for block in blocks:
        filtered, state = signal.sosfilt(sos, block, axis=0, zi=state)
        power = np.einsum("ij,ij->i", filtered, filtered)
        n = _SR // 10
        powers = np.add.reduceat(power, np.arange(0, len(power), n)) / n
        if len(power) % n:
            powers[-1] *= n / (len(power) % n)
        energies.extend(powers)
    size = min(4, len(energies))
    windows = np.convolve(energies, np.full(size, 1 / size), "valid")
    audible = windows[windows > 10 ** ((-70 + 0.691) / 10)]
    correction = 0
    if len(audible):
        active = audible[audible >= audible.mean() / 10]
        loudness = -0.691 + 10 * math.log10(active.mean())
        correction = min(target - loudness, 24)
    return np.float32(10 ** ((correction + adjust) / 20))


def _partner_gain(blocks):
    """Match a second lead, without bringing faint separation bleed to the front."""
    gain = _gain(blocks, -18, 0)
    # Match normally down to -27 LUFS (+9 dB). Below that, taper the
    # boost back to unity at -36 LUFS, including short male-only previews.
    return np.float32(min(gain, max(1., 10**(18/20) / gain)))


def _room():
    """Reproducible stereo room with early reflections and a damped diffuse tail."""
    rng = np.random.default_rng(924)
    t = np.arange(int(_SR * 1.35))[:, None] / _SR
    noise = rng.standard_normal((len(t), 2))
    tail = signal.sosfilt(signal.butter(2, [220, 6700], btype="bandpass",
                                       fs=_SR, output="sos"), noise, axis=0)
    tail *= np.clip((t - 0.028) / 0.035, 0, 1) * np.exp(-6.91 * t / 1.28)
    tail /= np.sqrt(np.sum(tail**2, axis=0))
    for i, ms in enumerate((19, 27, 36, 44, 57, 66)):
        tail[round(ms * _SR / 1000), i % 2] += (-1) ** (i // 2) * (0.32 - i * 0.03)
    return tail.astype(np.float32)


def _peaks(block):
    # Estimate inter-sample peaks at 2x, also guarding the actual sample peaks.
    over = signal.resample_poly(block, 2, 1, axis=0)
    peaks = np.abs(over).reshape(len(block), 4).max(axis=1)
    np.maximum(peaks, np.abs(block).max(axis=1), out=peaks)
    return np.maximum.reduceat(peaks, np.arange(0, len(block), _HOP))


def _limiter(peaks):
    # Adjacent control points both bound the enclosed 10 ms window. Interpolating
    # between them gives lookahead and avoids hard clipping or gain discontinuities.
    reduction = np.maximum(0, 20 * np.log10(np.maximum(peaks, 1e-9)) + 1.6)
    env = np.maximum(np.r_[0, reduction], np.r_[reduction, 0])
    np.maximum(env, np.quantile(reduction, 0.98) - 3, out=env)
    release = math.exp(-0.01 / 0.18)
    for i in range(1, len(env)):
        env[i] = max(env[i], env[i - 1] * release)
    return 10 ** (-env / 20)


_TONE = {
    # Bell and shelf responses in dB at 170, 380, 1300, 3200, 5700, 11000 Hz.
    "natural": (.35, -1.45, 0, 1.65, .35, 1.7),
    "clear": (.05, -2.6, 4., .6, 1., 1.4),
    "warm": (2.5, -.6, .2, .8, -.8, .3),
    "bright": (-.35, -1.9, .25, 2.8, 1.0, 3.8),
}


def _strength(beauty, amount):
    if (not isinstance(beauty, str) or beauty not in (*_TONE, "off")
            or type(amount) is not int or not 0 <= amount <= 100):
        raise ValueError("请选择有效的人声美化风格，强度为 0 到 100 的整数。")
    return amount / 100 if beauty != "off" else 0.


def _distinct(inputs, outputs):
    paths = {Path(p).resolve() for p in inputs}
    for path in outputs:
        path = Path(path).resolve()
        if path in paths or (path.exists() and any(p.exists() and p.samefile(path) for p in paths)):
            raise ValueError("原音轨、美化后的人声和混音请分别保存。")
        paths.add(path)


def _controls(track, amount, report):
    """Stereo-linked control envelopes sampled every 10 ms, including lookahead."""
    band = signal.butter(3, [4800, 11200], btype="bandpass", fs=_SR, output="sos")
    zi = np.zeros((len(band), 2, 2))
    levels, hiss = [], []

    def measure():
        nonlocal zi
        for x in _blocks(track, len(track)):
            s, zi = signal.sosfilt(band, x, axis=0, zi=zi)
            starts = np.arange(0, len(x), _HOP)
            for data, store in ((x, levels), (s, hiss)):
                power = np.einsum("ij,ij->i", data, data)
                store.extend(np.add.reduceat(power, starts) / np.minimum(_HOP, len(x)-starts))
            report(.03 + .22 * track.tell()/len(track), "正在分析人声强弱与齿音")
            yield x

    # Using a low meter target avoids the normal +24 dB mix gain ceiling.
    dry = _gain(measure(), -48, 0)
    level = 10*np.log10(np.maximum(levels, 1e-14))
    relative = 10*np.log10(np.maximum(hiss, 1e-14)) - level
    ref = np.percentile(level[level > level.max()-30], 68)
    # Attenuate the sibilant band selectively, preserving airy vowels and tails.
    sibilance = np.clip((relative + 15) * .6, 0, 8) * np.clip((level-ref+34)/15, 0, 1)
    sibilance = ndimage.gaussian_filter1d(ndimage.maximum_filter1d(sibilance, 3), 1.1)
    # Broad soft knee, brief lookahead and a slower release, without lifting room noise.
    loud = ndimage.gaussian_filter1d(level, 2)
    reduction = np.clip(.41 * np.logaddexp(0, (loud-ref+6)/2)*2, 0, 8)
    release = math.exp(-.01/.15)
    for i in range(1, len(reduction)):
        reduction[i] = max(reduction[i], reduction[i-1]*release)
    smooth = ndimage.gaussian_filter1d(reduction, 1.5)
    return dry, 10**(-amount*smooth/20), 1 - 10**(-amount*sibilance/20)


def _filtered(track, preset, amount, level, deess):
    # Symmetric FIRs with explicit left/right context. Discarding both margins
    # compensates group delay and avoids resets at streaming block boundaries.
    pad = 2048
    frequencies = [0, 20, 35, 55, 90, 170, 380, 1300, 3200, 5700, 11000, 18000, _SR/2]
    curve = np.array([-60, -30, -15, -5, -.5, *_TONE[preset], _TONE[preset][-1], 0])
    response = 1 + amount * (10**(curve/20)-1)
    eq = signal.firwin2(2*pad+1, frequencies, response, fs=_SR)[:, None]
    band = signal.firwin2(257, [0, 3500, 5300, 9800, 14000, _SR/2],
                          [0, 0, 1, 1, 0, 0], fs=_SR)[:, None]
    centers = (np.arange(len(level)) + .5) * _HOP
    for start in range(0, len(track), _BLOCK):
        end = min(len(track), start + _BLOCK)
        left, right = max(0, start-pad), min(len(track), end+pad)
        track.seek(left)
        data = track.read(right-left, dtype="float32", always_2d=True)
        x = np.pad(data, ((left-start+pad, end+pad-right), (0, 0)))
        tone = signal.oaconvolve(x, eq, mode="valid", axes=0)
        high = signal.oaconvolve(x[pad-128:len(x)-pad+128], band, mode="valid", axes=0)
        positions = np.arange(start, end)
        tone -= high * np.interp(positions, centers, deess)[:, None]
        tone *= np.interp(positions, centers, level)[:, None]
        yield np.broadcast_to(tone, (len(tone), 2)).astype("float32")


def polish(vocals: Path, output: Path, beauty="natural", beauty_amount=45, progress=None):
    """Render a time-aligned, loudness-matched solo, before any mix settings."""
    amount = _strength(beauty, beauty_amount)
    output = Path(output)
    if output.suffix.lower() != ".wav":
        raise ValueError("美化后的人声请保存为 WAV。")
    _distinct([vocals], [output])
    report = progress or (lambda fraction, message: None)
    report(.01, "正在读取原始人声")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        raw, final = root / "polish.wav", root / "solo.wav"
        with sf.SoundFile(_prepare(vocals, root/"source.wav", True)) as src:
            frames = len(src)
            if not amount:
                with sf.SoundFile(final, "w", _SR, 2, subtype="FLOAT") as dest:
                    for data in _blocks(src, frames):
                        dest.write(data)
            else:
                dry, level, deess = _controls(src, amount, report)
                peaks = []
                with sf.SoundFile(raw, "w", _SR, 2, subtype="FLOAT") as dest:
                    def process():
                        for block in _filtered(src, beauty, amount, level, deess):
                            peaks.extend(_peaks(block))
                            dest.write(block)
                            report(.25+.52*dest.tell()/frames, "正在修饰音色、平衡强弱和齿音")
                            yield block
                    wet = _gain(process(), -48, 0)
                match = np.clip(wet/dry, .5, 2.)
                controls = _limiter(np.asarray(peaks) * match) * match
                positions = np.arange(len(controls)) * _HOP
                with sf.SoundFile(raw) as track, sf.SoundFile(final, "w", _SR, 2, subtype="PCM_24") as dest:
                    for data in _blocks(track, frames):
                        end = track.tell()
                        data *= np.interp(np.arange(end-len(data), end), positions, controls)[:, None]
                        dest.write(data)
                        report(.77+.22*end/frames, "正在匹配原声响度")
        final.replace(output)
    report(1., "人声美化完成" if amount else "原声已就绪")
    return output


def _presence_gain(voice, music, frames, offset, vg, mg, focus):
    """Find simultaneous mid-band activity on the actual mix timeline."""
    sos = signal.butter(2, (720, 4800), btype="bandpass", fs=_SR, output="sos")
    curves = []
    for track, delay, gain in ((voice, offset, vg), (music, 0, mg)):
        energies = []
        state = np.zeros((len(sos), 2))
        for block in _blocks(track, frames, delay):
            mid, state = signal.sosfilt(sos, block.mean(axis=1), zi=state)
            edges = np.arange(0, len(mid), _HOP)
            energies.append(np.add.reduceat(mid**2, edges) / np.minimum(_HOP, len(mid)-edges))
        power = ndimage.uniform_filter1d(np.concatenate(energies), 9) * gain**2
        curves.append(10 * np.log10(np.maximum(power, 1e-12)))
    vocal, bed = curves
    # Don't react to leakage, room noise, or an already prominent singer.
    overlap = np.clip((vocal+48)/13, 0, 1) * np.clip((bed+46)/12, 0, 1)
    depth = 2.7 * (focus/100.) * overlap * np.clip((bed-vocal+12)/15, 0, 1)
    # A smooth release avoids pumping between syllables. No spectral edit
    # in rests beyond the short attack/release window.
    depth = ndimage.maximum_filter1d(depth, 15, origin=5, mode="constant")
    depth = ndimage.gaussian_filter1d(depth, 5, mode="nearest", truncate=3)
    return (1. - 10 ** (-depth / 20)).astype("float32")


def _make_space(block, track, start, mg, curve, kernel):
    """Subtract only a centred, zero-phase band. Keep the stereo sides intact."""
    i = start // _HOP
    points = curve[i:i + len(block)//_HOP + 2]
    if not points.any():
        return
    margin = len(kernel)//2
    resume = track.tell()
    track.seek(max(0, start-margin))
    pad = max(0, margin-start)
    mid = track.read(len(block)+2*margin-pad, dtype="float32",
                     always_2d=True, fill_value=0.).mean(axis=1)
    track.seek(resume)
    band = signal.fftconvolve(np.pad(mid,(pad,0)),kernel,mode="valid")
    scale = np.interp(np.arange(len(block)), np.arange(len(points))*_HOP, points)
    block -= (band * mg * scale)[:, None]


def mix(vocals: Path, instrumental: Path, output: Path, *, vocal_db=0.0,
        music_db=0.0, reverb=12, delay_ms=0, beauty="off", beauty_amount=45,
        beauty_output=None, progress=None, focus=0, partner=None):
    """Render a stereo mix. Voice effects and delay affect only the lead."""
    output = Path(output)
    enabled = _strength(beauty, beauty_amount) > 0
    solo = Path(beauty_output) if enabled and beauty_output is not None else None
    inputs = [vocals, instrumental] + ([partner] if partner is not None else [])
    _distinct(inputs, [output] + ([solo] if solo else []))
    fmt = output.suffix.lower()
    if fmt not in (".wav", ".mp3"):
        raise ValueError("混音格式支持 WAV 和 MP3。")
    if not (0 <= reverb <= 100 and -90 <= vocal_db <= 36 and -90 <= music_db <= 36
            and math.isfinite(delay_ms) and 0 <= focus <= 100):
        raise ValueError("混音参数超出范围，请恢复默认设置。")
    report = progress or (lambda fraction, message: None)
    offset = round(delay_ms * _SR / 1000)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        report(0.01, "正在读取音轨")
        backing_path = _prepare(instrumental, root / "backing.wav")
        partner_path = _prepare(partner, root / "partner.wav") if partner is not None else None
        if enabled:
            notify = report
            voice_path = polish(vocals, solo or root/"solo.wav", beauty, beauty_amount,
                                lambda p, m: notify(.01+.38*p, m))
            report = lambda p, m: notify(.39+.61*p, m)
        else:
            voice_path = _prepare(vocals, root / "voice.wav")
        raw = root / "raw.wav"
        wav = root / "master.wav"
        with (sf.SoundFile(str(voice_path)) as voice, sf.SoundFile(str(backing_path)) as music,
              (sf.SoundFile(str(partner_path)) if partner_path is not None else nullcontext()) as kept):
            frames = len(music)
            report(0.08, "正在测量人声响度")
            vg = _gain(_blocks(voice, frames, offset), -18, vocal_db)
            if kept is not None:
                report(0.14, "正在匹配保留的女声响度")
                pg = _partner_gain(_blocks(kept, frames))
                partner_blocks = _blocks(kept, frames)
            report(0.19, "正在测量伴奏响度")
            mg = _gain(_blocks(music, frames), -18, music_db)
            if focus:
                report(.24, "正在找出伴奏盖住人声的位置")
                presence = _presence_gain(voice, music, frames, offset, vg, mg, focus)
                kernel = signal.firwin(257, [720,4800], pass_zero=False, fs=_SR).astype("float32")
            if reverb:
                impulse = _room()
                carry = np.zeros((len(impulse) - 1, 2), dtype=np.float32)
            peaks, done = [], 0
            with sf.SoundFile(str(raw), "w", _SR, 2, subtype="FLOAT") as dest:
                for v, m in zip(_blocks(voice, frames, offset), _blocks(music, frames)):
                    v *= vg
                    m *= mg
                    if focus:
                        _make_space(m, music, done, mg, presence, kernel)
                    if reverb:
                        wet = signal.fftconvolve(v.mean(axis=1, keepdims=True), impulse, axes=0)
                        wet[:len(carry)] += carry
                        carry = wet[len(v):].copy()
                        v += wet[:len(v)] * (reverb * 0.0065)
                    m += v
                    if kept is not None:
                        m += next(partner_blocks) * pg
                    peaks.extend(_peaks(m))
                    dest.write(m)
                    done += len(m)
                    report(0.30 + 0.45 * done / frames, "正在混合人声与伴奏")

        gain = _limiter(np.asarray(peaks))
        positions = np.arange(len(gain)) * _HOP
        with sf.SoundFile(str(raw)) as track, sf.SoundFile(str(wav), "w", _SR, 2, subtype="PCM_24") as dest:
            done = 0
            for data in _blocks(track, frames):
                end = done + len(data)
                data *= np.interp(np.arange(done, end), positions, gain)[:, None]
                dest.write(data)
                done = end
                report(0.75 + 0.2 * done / frames, "正在保护峰值，防止爆音")
        if fmt == ".mp3":
            report(0.96, "正在导出 MP3")
            mp3 = root / "master.mp3"
            _decode(wav, "-c:a", "libmp3lame", "-b:a", "320k", str(mp3))
            mp3.replace(output)
        else:
            wav.replace(output)
    report(1.0, "混音已导出")
    return output
