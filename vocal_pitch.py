"""Plan local edits on 100 Hz monophonic pitch tracks, in cents relative to A4."""
from numbers import Integral

import numpy as np
from scipy import ndimage


def _curve(hz):
    hz = np.asarray(hz, dtype=np.float64)
    if hz.ndim != 1 or not np.isfinite(hz).all() or (hz < 0).any():
        raise ValueError("音高曲线应为一维的非负有限数列。")
    # Keep gaps distinct from A4 (0 cents) throughout the analysis.
    pitch = np.full(len(hz), np.nan)
    pitch[hz > 0] = 1200 * np.log2(hz[hz > 0] / 440.)
    return pitch


def _ease(x, lo, hi):
    u = np.clip((x - lo) / (hi - lo), 0., 1.)
    return u*u*(3 - 2*u)


def _harmonic_support(samples, indices, expected, observed):
    """Relative support for a held note vs a competing pitch at 100 Hz."""
    # 54 ms of the original 16 kHz mono signal, centered on each pitch frame.
    # Compare harmonics, because the fundamental may be weak or missing.
    frames = samples[indices[:, None]*160 + np.arange(-432, 432)]
    power = np.abs(np.fft.rfft(frames*np.hanning(864), n=2048))**2
    bins = np.fft.rfftfreq(2048, 1/16000)
    use = (bins >= 85) & (bins <= 1600)
    freq, power = bins[use], power[:, use]
    def strength(hz):
        harmonic = np.clip(np.rint(freq/hz[:, None]), 1, 6)
        distance = np.abs(freq - harmonic*hz[:, None])
        return (power*np.maximum(0., 1-distance/35.)**2).sum(axis=1)
    wanted, tracked = strength(expected), strength(observed)
    # Silence and broadband noise are insufficient evidence to rewrite a note.
    return ((wanted > 2.*tracked) & (wanted > .18*power.sum(axis=1)) &
            (np.mean(frames**2,axis=1) > 1.e-6))


def guard_melody(samples, hz):
    """Correct brief switches to a secondary voice before RVC synthesis.

    Return a copy of the input F0 and half-open regions in 10 ms frames.
    Only the unshifted source can provide evidence for a different pitch.
    """
    audio = np.asarray(samples)
    corrected = np.asarray(hz).copy()
    cents = _curve(corrected)
    if audio.ndim != 1 or len(audio) != 160*len(cents):
        raise ValueError('需要与原唱音高对齐的 16 kHz 单声道人声。')
    jumps = np.flatnonzero(np.abs(np.diff(cents)) > 90) + 1
    regions = []
    for pos, a in enumerate(jumps):
        if a < 6 or (regions and a < regions[-1][1]):
            continue
        for b in jumps[pos+1:]:
            if b-a > 17 or b+6 > len(cents):
                break
            if b-a < 3 or not np.isfinite(cents[a-6:b+6]).all():
                continue
            sides = np.r_[cents[a-6:a], cents[b:b+6]]
            if np.ptp(sides) > 175 or abs(cents[a-1]-cents[b]) > 90:
                continue
            line = np.linspace(cents[a-1], cents[b], b-a+2)[1:-1]
            distance = np.abs(cents[a:b]-line)
            if distance.max() < 150:
                continue
            away = distance > 90
            if not away[0] or not away[-1] or away.mean() < .55:
                continue
            idx = np.flatnonzero(away)+a
            held = 440.*np.exp2(line[away]/1200.)
            evidence = _harmonic_support(audio,idx,held,corrected[idx])
            if evidence.mean() < .60 or evidence.sum() < 2:
                continue
            # Keep any correct frames between closely spaced jumps.
            corrected[idx] = held
            regions.append((int(a),int(b)))
            break
    return corrected, regions


def _repair(pitch, reference, mask):
    """Only bridge brief, isolated jumps which return to the same held note."""
    jumps = np.flatnonzero(np.abs(np.diff(pitch)) > 180) + 1
    for a, b in zip(jumps[:-1], jumps[1:]):
        if b - a > 15 or a < 6 or b + 6 > len(pitch):
            continue
        region = slice(a-6, b+6)
        if not np.isfinite(pitch[region]).all():
            continue
        sides = np.r_[pitch[a-6:a], pitch[b:b+6]]
        if np.ptp(sides) > 75:
            continue
        u = np.arange(1, b-a+1) / (b-a+1)
        bridge = (1-u)*pitch[a-1] + u*pitch[b]
        jump = pitch[a:b] - bridge
        if np.min(np.abs(jump)) < 215 or np.ptp(jump) > 105:
            continue
        if reference is not None:
            # A turn sung on both tracks is intentional until proven otherwise.
            guide = reference[region]
            if (not np.isfinite(guide).all() or
                    np.max(np.abs(guide - np.median(sides))) > 80 or np.ptp(guide) > 95):
                continue
            # Recover the original singer's modulation, matched at both edges.
            bridge += reference[a:b] - ((1-u)*reference[a-1] + u*reference[b])
        elif b-a > 4 or np.max(np.abs(np.abs(jump) - 1200)) > 65:
            # Without a guide, only a very short octave spike is convincing.
            continue
        pitch[a:b] = bridge
        mask[a:b] = True


def _transitions(line):
    """Find connected note changes without cutting at each vibrato cycle.

    A bend has a sustained displacement on the slower track and a matching
    local slope on the faster one. Mask the moving part only, so that the
    neighbouring syllables can still be tuned independently.
    """
    fast = ndimage.gaussian_filter1d(line, 2., mode='nearest', order=1)
    slow = ndimage.gaussian_filter1d(line, 7., mode='nearest')
    pad = np.pad(slow, 10, mode='edge')
    move = pad[20:] - pad[:-20]
    changing = (np.abs(move) > 45) & (np.abs(fast) > 2.4) & (move*fast > 0)
    return ndimage.binary_closing(changing, np.ones(4, dtype=bool))


def _reference(reference, part, steady, center):
    if reference is None:
        return None
    ref = reference[part][steady]
    valid = ref[np.isfinite(ref)]
    if len(valid) < .8*len(ref):
        return None
    median = np.median(valid)
    if abs(median-center) >= 70 or np.median(np.abs(valid-median)) > 42:
        return None
    return median


def _holds(pitch, reference):
    """Estimate each note's centre from its stable interior only."""
    voiced = np.isfinite(pitch)
    cuts = (voiced[1:] != voiced[:-1]) | (np.abs(np.diff(pitch)) > 85)
    edges = np.r_[0, np.flatnonzero(cuts)+1, len(pitch)]
    for a, b in zip(edges[:-1], edges[1:]):
        if b-a < 12 or not voiced[a]:
            continue
        moving = _transitions(pitch[a:b])
        windows = np.flatnonzero(np.diff(~moving, prepend=False, append=False))
        for i, j in zip(windows[::2], windows[1::2]):
            length = j-i
            if length < 12:
                continue
            part = slice(a+i, a+j)
            line = pitch[part]
            # A short interval covering a bend or the tail of a turn has no
            # convincing centre even when it briefly comes to rest.
            if length < 24 and np.ptp(line) > 48:
                continue
            span = abs(line[-1] - line[0])
            if span > max(45., .85*length) and span > .85*np.abs(np.diff(line)).sum():
                continue
            # Protect the attack and release. A short note has a short fade,
            # a long one has room to breathe in and out of the correction.
            pos = np.arange(length)
            weight = _ease(np.minimum(pos, pos[::-1]), 2, min(9, 2+length//6))
            steady = weight > .5
            contour = ndimage.gaussian_filter1d(line, 8., mode='reflect')
            center = np.median(contour[steady])
            # A slow directional slide can survive the faster change detector.
            if np.ptp(contour[steady]) > 85 or np.ptp(line[steady]) > 180:
                continue
            guide = _reference(reference, part, steady, center)
            # Below 160 ms an ornament or consonant is quite likely. Demand
            # independent evidence of an offset before touching such a note.
            if length < 16 and (guide is None or abs(guide-center) < 12 or np.ptp(line[steady]) > 35):
                continue
            yield part, contour, weight, center, guide


def _tuning(notes):
    """Estimate the recording's tuning from different notes, not one long vowel."""
    centers = np.array([c if g is None else g for _, _, _, c, g in notes])
    if len(centers) < 4 or len(np.unique(np.round(centers/100))) < 3:
        return 0.
    mean = np.mean(np.exp(2j*np.pi*centers/100))
    if abs(mean) < .55:
        return 0.
    return np.angle(mean)*100/(2*np.pi)


def _pull(center, guide, tuning):
    # The reference resolves ambiguous semitone boundaries when the two
    # singers are close. Never snap a moving frame to its nearest note.
    anchor = center if guide is None else .25*center + .75*guide
    grid = tuning + 100*round((anchor-tuning)/100)
    confidence = 1 - _ease(abs(grid-anchor), 35, 50)
    goal = grid if guide is None else .75*grid + .25*guide
    # Leave the last few cents of a good performance completely alone.
    return confidence * _ease(abs(goal-center), 4, 10) * np.clip(goal-center, -40, 40)


def _jitter(line):
    """High-pass twice to isolate fast irregular motion above singing vibrato."""
    smooth = ndimage.gaussian_filter1d
    high = line - smooth(line, 1.6)
    return high - smooth(high, 1.6)


def _unshared_jitter(line, reference):
    jitter = _jitter(line)
    if reference is not None and np.isfinite(reference).all():
        # Do not smooth away a small articulation present in BOTH voices.
        guide = _jitter(reference)
        shared = np.sign(jitter)*np.clip(np.sign(jitter)*guide, 0., np.abs(jitter))
        jitter -= shared
    rms = np.sqrt(ndimage.gaussian_filter1d(jitter*jitter, 2.5))
    return jitter * _ease(rms, 2.8, 6.)


def plan_pitch(f0, reference=None, tune=58, stability=62, vibrato=96, repair=True):
    """Return target Hz and a mask for localized re-rendering, one frame per 10 ms.

    The optional, time-aligned reference must already include any octave shift.
    Strengths are percentages. Vibrato controls protection (100 preserves it).
    """
    for value in (tune, stability, vibrato):
        if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value <= 100:
            raise ValueError("修音参数应为 0 到 100 之间的整数。")
    if not isinstance(repair, (bool, np.bool_)):
        raise ValueError("请确认异常音符修复开关。")
    pitch = _curve(f0)
    guide = None if reference is None else _curve(reference)
    if guide is not None and guide.shape != pitch.shape:
        raise ValueError("原唱与干声音高曲线长度不一致。")
    dtype = np.float32 if np.asarray(f0).dtype == np.float32 else np.float64
    target = np.array(f0, dtype=dtype, copy=True)
    repairs = np.zeros(len(pitch), dtype=bool)
    if repair:
        _repair(pitch, guide, repairs)
        target[repairs] = 440*np.exp2(pitch[repairs]/1200)
    if not tune and not stability and vibrato == 100:
        return target, repairs

    notes = list(_holds(pitch, guide))
    tuning = _tuning(notes)
    for part, contour, weight, center, ref in notes:
        pull = tune/100 * _pull(center, ref, tuning)
        # Slow drift and fast jitter are handled separately. Neither requires
        # quantising the whole note to a constant pitch or replacing its vibrato.
        baseline = ndimage.gaussian_filter1d(contour, 8., mode="reflect")
        # Reflected padding can mistake the first half-cycle of vibrato for
        # drift. Wait for sufficient context on both sides of the frame.
        pos = np.arange(len(contour))
        drift = _ease(np.minimum(pos, pos[::-1]), 5, 24) * (center-baseline)
        line = pitch[part]
        jitter = _unshared_jitter(line, guide[part] if ref is not None else None)
        soften = .45*(1-vibrato/100) * (contour - line + jitter)
        cents = weight * np.clip(pull + stability/100*(drift-jitter) + soften, -40, 40)
        target[part] *= np.exp2(cents/1200)
    return target, repairs
