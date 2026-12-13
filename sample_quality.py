"""Local phrase screening and pitch statistics for mono 40 kHz training material."""

from __future__ import annotations

from hashlib import blake2b
from pathlib import Path

import numpy as np
from scipy import fft, ndimage, signal
import soundfile as sf


SR = 40000
FPS = 50
HOP = SR // FPS
_RATE = 16000
_PITCH_HOP = _RATE // FPS


def _pitch(audio):
    """Estimate f0 from the first strong normalized correlation peak in 60 ms."""
    down = signal.resample_poly(audio, 2, 5)
    width = 3 * _PITCH_HOP
    x = np.lib.stride_tricks.sliding_window_view(down, width)[::_PITCH_HOP]
    x = x - x.mean(axis=1, keepdims=True)
    # Zero padding prevents the end of each frame wrapping onto its start.
    lags = np.arange(302)
    size = fft.next_fast_len(width + len(lags))
    corr = fft.irfft(np.abs(fft.rfft(x, size))**2, size)[:, :len(lags)]
    energy = np.pad(np.cumsum(x*x, axis=1), ((0, 0), (1, 0)))
    denom = energy[:, width-lags] + energy[:, -1:] - energy[:, lags]
    score = 2 * corr / np.maximum(denom, 1e-10)
    peaks = (score[:, 1:-1] >= score[:, :-2]) & (score[:, 1:-1] > score[:, 2:])
    peaks[:, :13] = False
    local = np.where(peaks, score[:, 1:-1], 0)
    threshold = np.maximum(.54, .91 * local.max(axis=1, keepdims=True))
    ix = (local >= threshold).argmax(axis=1) + 1
    r = np.arange(len(ix))
    left, mid, right = score[r, ix-1], score[r, ix], score[r, ix+1]
    # Sub-sample peak interpolation matters for high notes.
    period = ix + .5 * (right-left) / np.maximum(2*mid-left-right, 1e-8)
    freq = _RATE / np.maximum(period, 1)
    return np.where((ix > 1) & (freq >= 54) & (freq <= 1100), freq, 0)


def _measure(samples, report):
    n = (len(samples) + HOP - 1) // HOP
    freq, rms, peak = np.zeros((3, n))
    pos = np.zeros(n, dtype=np.int64)
    clip = np.zeros(n, dtype=bool)
    for i in range(0, n, FPS * 10):
        j = min(n, i + FPS * 10)
        raw = np.zeros((j-i+2)*HOP, dtype=np.float32)
        a, b = max(0, (i-1)*HOP), min(len(samples), (j+1)*HOP)
        start = a - (i-1)*HOP
        raw[start:start+b-a] = samples[a:b]
        if not np.isfinite(raw).all():
            raise ValueError("录音含有无效采样，请重新导出。")
        block = raw[HOP:-HOP].reshape(-1, HOP)
        absval = np.abs(block)
        peak[i:j] = absval.max(axis=1)
        pos[i:j] = absval.argmax(axis=1) + np.arange(i, j)*HOP
        rms[i:j] = np.sqrt(np.mean(block*block, axis=1))
        flat = (absval[:, 1:] >= .2) & (np.diff(block, axis=1) == 0)
        clip[i:j] = ((absval >= .9995).mean(axis=1) > .04) | (flat.mean(axis=1) > .03)
        freq[i:j] = _pitch(raw)
        report(.04 + .56*j/n, "检查音量、削波和音高")
    return rms, peak, pos, clip, freq


def _runs(mask):
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return list(zip(edges[::2], edges[1::2]))


def _eligible(mask, voiced):
    # The training slicer needs at least 750 ms per phrase and some clear voicing.
    keep = np.zeros_like(mask)
    for a, b in _runs(mask):
        if b-a >= 38 and voiced[a:b].sum() >= 12:
            keep[a:b] = True
    return keep


def _whole_hash(samples):
    # Ignore digital silence added before or after an otherwise identical take.
    def leading(x):
        for start in range(0, len(x), SR):
            present = x[start:start+SR] != 0
            if present.any():
                return start + int(present.argmax())
        return len(x)

    a = leading(samples)
    b = len(samples) - leading(samples[::-1])
    return "f:" + blake2b(samples[a:b], digest_size=16).hexdigest()


def _fingerprints(samples, peak, pos, candidates):
    # A regular grid plus anchors at local waveform maxima. The latter survive
    # changes in leading silence and edits off the 20 ms grid. Never match notes
    # by pitch alone. The normalized waveform retains consonants, timbre and phase.
    marks = (peak == ndimage.maximum_filter1d(peak, 13)) & candidates
    centers = set(range(SR//4, len(samples), SR//2))
    centers.update(int(pos[a]) for a, _ in _runs(marks))
    half = SR // 5
    for center in sorted(centers):
        i = center // HOP
        if not candidates[i] or center < half or center+half > len(samples):
            continue
        region = samples[center-half:center+half:5]
        scale = float(np.max(np.abs(region)))
        if scale > 1e-6:
            pcm = np.rint(region * (2047 / scale)).astype("<i2")
            yield i, "p:" + blake2b(pcm, digest_size=12).hexdigest()


def _repeats(entries, keep, seen, freq):
    """Require corroborating matches before removing part of a sustained vowel."""
    duplicate = np.zeros_like(keep)
    last, first_phrase = {}, {}
    matches = []
    phrase = np.cumsum(~keep)
    for i, key in entries:
        j = last.get(key, i)
        last[key] = i
        earlier = key in seen or phrase[i] != first_phrase.setdefault(key, phrase[i])
        if earlier or i - j >= FPS:
            matches.append((i, key, earlier))
    start = 0
    for end, (i, _, _) in enumerate(matches):
        if end+1 < len(matches) and matches[end+1][0] - i <= FPS:
            continue
        group = matches[start:end+1]
        # A held, exactly periodic tone may have a repeating fingerprint but
        # no second performance. Retain it within the same uninterrupted phrase.
        pitches = freq[group[0][0]:i+1]
        pitches = pitches[pitches > 0]
        variable = len(pitches) and np.ptp(pitches) > np.median(pitches) * .02
        if any(entry[2] for entry in group) or (variable and len({entry[1] for entry in group}) >= 2):
            duplicate[max(0, group[0][0]-20):i+21] = True
        start = end + 1
    return duplicate & keep


def analyze(source: Path, cleaned: Path, seen: set[str], progress) -> dict:
    """Screen one recording. Only commit fingerprints after a successful write."""
    report = progress or (lambda fraction, message: None)
    report(.01, "检查录音格式")
    source, cleaned = Path(source), Path(cleaned)
    if source.resolve() == cleaned.resolve():
        raise ValueError("原始录音和筛选结果请分别保存。")
    with sf.SoundFile(source) as track:
        if track.samplerate != SR or track.channels != 1:
            raise ValueError("录音需要先转为 40 kHz 单声道。")
        if len(track) > SR*3600:
            raise ValueError("单个录音最长支持 60 分钟。")
        samples = track.read(dtype="float32")
    issues = []
    result = dict(duration=len(samples)/SR, usable=0., voiced=0., pitches=[0.]*128,
                  fingerprints=[], issues=issues)

    def reject(reason):
        if reason:
            issues.append(reason)
        report(1., "已跳过不可用的录音")
        return result

    if len(samples) < .75*SR:
        return reject("录音太短，请至少清唱一句完整的歌词。")
    whole = _whole_hash(samples)
    if whole in seen:
        return reject("已收录过相同的录音，已跳过重复文件。")
    rms, peak, pos, clip, freq = _measure(samples, report)
    threshold = np.clip(np.percentile(rms, 90)*.005, .000025, .0002)
    active = rms > threshold
    if not active.any():
        return reject("录音接近静音，请确认麦克风已打开。")
    damaged = ndimage.maximum_filter1d(clip, 5)
    if damaged.any():
        issues.append("已剔除削波失真的片段，下次请调低麦克风增益。")
    # Exclude a sustained power-line buzz, while keeping notes that merely
    # pass through those frequencies or have a singer's pitch movement.
    hum = np.zeros_like(active)
    for hz in (60, 100, 120):
        for a, b in _runs(np.abs(freq-hz) < .35):
            if b-a >= FPS and np.std(freq[a:b]) < .10:
                hum[a:b] = True
    if hum.any():
        issues.append("已跳过持续的低频嗡声。")
    voiced = active & ~damaged & ~hum & (freq > 0)
    voiced &= ndimage.uniform_filter1d(voiced.astype(float), 5) >= .4
    nearby = ndimage.maximum_filter1d(voiced, 17)
    if (active & ~damaged & ~hum & ~nearby).sum() > FPS//2:
        issues.append("已跳过持续噪声或无法辨认音高的片段。")
    if (~active & ~nearby).sum() > FPS//2:
        issues.append("已裁去长时间静音，保留短暂停顿与换气。")
    keep = _eligible(nearby & ~damaged, voiced)
    if not keep.any():
        return reject("没有足够清晰、连续的发声，请在安静环境中清唱。")
    report(.65, "比对声音库中的重复录音")
    entries = list(_fingerprints(samples, peak, pos, keep & voiced))
    duplicate = _repeats(entries, keep, seen, freq)
    if duplicate.any():
        issues.append("已跳过与库中素材或本次录音重复的片段。")
        keep = _eligible(keep & ~duplicate, voiced)
    if not keep.any():
        return reject(None)

    report(.85, "整理可用片段和音域分布")
    kept_peak = float(peak[keep].max())
    if kept_peak < .04:
        issues.append("录音偏轻，已适当提高音量。")
    gain = min(.92 / kept_peak, 250.)
    fade = np.sin(np.linspace(0, np.pi/2, SR//200))**2
    cleaned.parent.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(cleaned, "w", SR, 1, subtype="FLOAT", format="WAV") as dest:
        for a, b in _runs(keep):
            stop = min(len(samples), b*HOP)
            for start in range(a, b, 10*FPS):
                end = min(b, start+10*FPS)
                part = samples[start*HOP:end*HOP] * gain
                if start == a:
                    part[:len(fade)] *= fade
                # The last few milliseconds may straddle a 10-second boundary.
                remaining = max(0, stop - end*HOP)
                if remaining < len(fade):
                    count = min(len(part), len(fade)-remaining)
                    part[-count:] *= fade[remaining:remaining+count][::-1]
                dest.write(part)
        length = dest.tell()/SR
    midi = np.rint(69 + 12*np.log2(freq[keep & voiced]/440)).astype(int)
    hist = np.bincount(midi, minlength=128) / FPS
    # The final frame can have fewer than 20 ms of original data.
    if keep[-1] and voiced[-1] and len(samples) % HOP:
        hist[midi[-1]] -= (HOP - len(samples) % HOP)/SR
    keys = {key for i, key in entries if keep[i]} | {whole}
    result.update(usable=length, voiced=round(float(hist.sum()), 6),
                  pitches=hist.tolist(), fingerprints=sorted(keys - seen))
    seen.update(keys)
    report(1., "已完成录音筛选")
    return result


def _note(i):
    return ("C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B")[i%12] + str(i//12-1)


def pitch_report(pitches) -> dict:
    """Describe the comfortable observed register, with no universal high target."""
    hist = np.asarray(pitches, dtype=float)
    if hist.shape != (128,) or not np.all(np.isfinite(hist)) or np.any(hist < 0):
        raise ValueError("音域统计需要完整的 128 项音高时长。")
    total = float(hist.sum())
    if total:
        low, middle, high = np.searchsorted(np.cumsum(hist), np.array([.02, .5, .98])*total)
    else:
        low = middle = high = 60
    a, b = max(1, middle-3), min(127, middle+4)
    ranges = (f"{_note(a-1)} 及以下", f"{_note(a)}–{_note(b-1)}", f"{_note(b)} 及以上")
    bands = [dict(label=name, range=span if total else "—", seconds=round(float(group.sum()), 3))
             for name, span, group in zip(("低音区", "中音区", "高音区"), ranges,
                                         (hist[:a], hist[a:b], hist[b:]))]
    tips = []
    if not total:
        tips.append("先用舒服的音高录一段主歌和副歌，安静清唱即可。")
    else:
        if total < 600:
            tips.append("可分几次录到 10 分钟左右，每次换几句歌词，尽量包含不同元音和咬字。")
        if bands[0]["seconds"] < total*.12:
            tips.append("补录几句偏低的主歌，用自然说话的音量唱，避免刻意压低嗓子。")
        if bands[2]["seconds"] < total*.12:
            tips.append("补录几句稍高的副歌，到自己能轻松唱到的位置就好。")
        if bands[1]["seconds"] < total*.25:
            tips.append("多唱几句舒适音区的连贯旋律，让高低音之间的衔接更自然。")
        if not tips:
            tips.append("已覆盖常用音区，可以再补一些轻唱、长音和快节奏歌词。")
    return dict(low_note=_note(low) if total else "—",
                high_note=_note(high) if total else "—", bands=bands, tips=tips)
