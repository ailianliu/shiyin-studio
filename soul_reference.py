"""Pick a single contiguous SoulX prompt from an enabled, screened recording."""
import math
import re

from library import ROOT, VOICES
from profiles import MANIFEST, SINGING, GUIDE_STEPS

RATE = 24000
MIN_SECONDS = 6
DEMO_ID = '0' * 31 + '1'
_ID = re.compile('[0-9a-f]{32}')


def _seconds(value):
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.
    return seconds if math.isfinite(seconds) and seconds > 0 else 0.


def choices(info):
    """Metadata only. The UI may show short clips with the six-second minimum."""
    profile = info.get('id')
    if info.get('demo') and profile == DEMO_ID:
        return [dict(id=DEMO_ID, name='晴窗 · 合成试音', seconds=29., guide_step='melody')]
    if (info.get('schema') != MANIFEST or not isinstance(profile, str)
            or not _ID.fullmatch(profile)):
        return []
    candidates = []
    for row in info.get('samples', []):
        key = row.get('id')
        if not row.get('enabled') or not isinstance(key, str) or not _ID.fullmatch(key):
            continue
        step = row.get('guide_step', 'free')
        if step not in GUIDE_STEPS:
            step = 'free'
        duration = _seconds(row.get('usable'))
        voiced = _seconds(row.get('voiced'))
        priority = 0 if step in SINGING else 1 if step == 'free' else 2
        # Prefer dense singing over a long but poorly voiced recording.
        density = min(1., voiced / max(duration, .01))
        rank = (duration < MIN_SECONDS, priority, voiced < 3, -density, -min(duration, 10.))
        candidates.append((rank, dict(id=key, name=row.get('name') or '清唱录音',
                                      seconds=duration, guide_step=step)))
    return [item for _, item in sorted(candidates, key=lambda pair: pair[0])]


def _path(info, key):
    # Both path components originate in the validated manifest, never from a
    # filename, display name or raw request. Reject symbolic links and junctions.
    if info.get('demo') and info['id'] == key == DEMO_ID:
        expected = ROOT / 'demo' / 'vocals.wav'
    else:
        expected = VOICES / info['id'] / 'samples' / key / 'clean.wav'
    if expected.resolve(strict=True) != expected.absolute() or not expected.is_file():
        raise ValueError('参考录音位置无效，请从声音库重新选择。')
    return expected


def _window(samples):
    """Score 20 ms sliding windows on pitch, energy, pauses and clipping."""
    import numpy as np
    from scipy.ndimage import maximum_filter1d
    from sample_quality import FPS, HOP, _measure

    frames = len(samples) // HOP
    if frames < MIN_SECONDS * FPS:
        return None
    rms, _, _, clipped, hz = _measure(samples[:frames * HOP], lambda *_: None)
    loud = max(.0005, float(np.percentile(rms, 90)))
    active = rms > max(.0002, loud * .02)
    voiced = active & (hz > 0) & ~clipped
    # Do not bridge long gaps or splice distant syllables into a prompt.
    gap = ~maximum_filter1d(active, size=35, mode='constant')
    counts = np.stack([active, voiced, clipped, gap]).cumsum(axis=1)
    counts = np.pad(counts, ((0, 0), (1, 0)))
    best = None
    for seconds in (10, 9, 8, 7, 6):
        n = seconds * FPS
        if n > frames:
            continue
        sound, sung, damaged, pauses = (counts[:, n:] - counts[:, :-n]) / n
        valid = (sound >= .70) & (sung >= .4) & (damaged <= .01) & (pauses == 0)
        if not valid.any():
            continue
        # Prefer a longer phrase if similarly clear, with low energy at both cuts.
        edges = np.minimum(1., (rms[:frames-n+1] + rms[n-1:]) / (2*loud))
        scores = .72*sung + .28*sound + .015*(seconds-6) - 3*damaged - .045*edges
        pos = int(np.argmax(np.where(valid, scores, -np.inf)))
        if best is None or scores[pos] > best[0]:
            best = float(scores[pos]), pos*HOP, (pos+n)*HOP
    return best


def _read(path, demo):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from sample_quality import SR

    best = None
    with sf.SoundFile(path) as track:
        rate = track.samplerate
        if (rate, track.channels) != ((44100, 2) if demo else (SR, 1)):
            raise ValueError('参考录音格式异常，请在声音库中重新导入录音。')
        if len(track) < MIN_SECONDS*rate:
            raise ValueError('参考录音太短。请选至少 6 秒的连续清唱。')
        # Bound memory for long recordings. Every 10 s candidate fits in a block.
        for offset in range(0, len(track)-MIN_SECONDS*rate+1, 20*rate):
            track.seek(offset)
            block = track.read(30*rate, dtype='float32')
            if demo:
                block = resample_poly(block.mean(axis=1), 400, 441)
            candidate = _window(block)
            if candidate is not None and (best is None or candidate[0] > best[0]):
                quality, a, b = candidate
                best = quality, offset/rate + a/SR, block[a:b].copy()
                if quality >= .91:
                    break
            if offset + 30*rate >= len(track):
                break
    if best is None:
        raise ValueError('这段录音缺少连续清晰的人声，请换一段至少 6 秒的无伴奏清唱。')
    _, start, phrase = best
    phrase -= phrase.mean()
    wave = resample_poly(phrase, 3, 5).astype('float32', copy=False)
    fade = np.sin(np.linspace(0, np.pi/2, RATE//100))**2
    wave[:len(fade)] *= fade
    wave[-len(fade):] *= fade[::-1]
    peak = float(np.max(np.abs(wave)))
    if not math.isfinite(peak) or peak < .0005:
        raise ValueError('参考录音过轻或已损坏，请更换一段清晰的清唱。')
    wave *= .86 / peak
    return np.ascontiguousarray(wave), round(start, 3)


def choose(info, sample_id=''):
    """Return mono float32 24 kHz audio and times relative to the screened file."""
    items = choices(info)
    if sample_id != '':
        items = [item for item in items if item['id'] == sample_id]
        if not items:
            raise ValueError('找不到这段参考录音，可能已停用。请在当前声音库中重新选择。')
    if not items:
        raise ValueError('此音色没有可用的参考录音。请在声音库中添加或启用清唱录音。')
    error = None
    for item in items:
        try:
            if item['seconds'] < MIN_SECONDS:
                raise ValueError('参考录音太短。请选至少 6 秒的连续清唱。')
            path = _path(info, item['id'])
            wave, start = _read(path, bool(info.get('demo') and info['id'] == DEMO_ID))
            return wave, dict(id=item['id'], name=item['name'], start=start, seconds=len(wave)/RATE)
        except ValueError as exc:
            error = exc
        except (OSError, RuntimeError):
            error = ValueError('无法读取这段清唱，请检查声音库备份或更换参考录音。')
        if sample_id or len(items) == 1:
            raise error
    raise ValueError('没有找到适合的参考人声，请添加或启用至少 6 秒的连续清唱。')
