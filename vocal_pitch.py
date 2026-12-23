"""Conservative edits to 100 Hz monophonic F0 tracks, independent of rendering.

Mac edition adds a reference-aware automatic mode.
"""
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


def _repair(pitch, reference, mask, *, require_guide=False):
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
        if reference is not None and np.isfinite(reference[a:b]).any():
            # A turn sung on both tracks is intentional until proven otherwise.
            guide = reference[region]
            if (not np.isfinite(guide).all() or
                    np.max(np.abs(guide - np.median(sides))) > 80 or np.ptp(guide) > 95):
                continue
            # Recover the original singer's modulation, matched at both edges.
            bridge += reference[a:b] - ((1-u)*reference[a-1] + u*reference[b])
        elif require_guide or b-a > 4 or np.max(np.abs(np.abs(jump) - 1200)) > 65:
            # Without a guide, only a very short octave spike is convincing.
            continue
        pitch[a:b] = bridge
        mask[a:b] = True


def _holds(pitch, reference):
    """Yield steady note interiors and their contours, in cents relative to A4."""
    voiced = np.isfinite(pitch)
    cuts = (voiced[1:] != voiced[:-1]) | (np.abs(np.diff(pitch)) > 85)
    edges = np.r_[0, np.flatnonzero(cuts)+1, len(pitch)]
    for a, b in zip(edges[:-1], edges[1:]):
        if b-a < 18 or not voiced[a]:
            continue
        # Separate the slow contour from the faster vibrato. Strong motion
        # over 340 ms usually marks a transition, slide or melodic ornament.
        slow = ndimage.gaussian_filter1d(pitch[a:b], 8., mode="nearest")
        span = ndimage.maximum_filter1d(slow, 35) - ndimage.minimum_filter1d(slow, 35)
        windows = np.flatnonzero(np.diff(span < 36, prepend=False, append=False))
        for i, j in zip(windows[::2], windows[1::2]):
            if j-i < 18:
                continue
            pos = np.arange(j-i)
            weight = _ease(np.minimum(pos, pos[::-1]), 2, 9) * (1-_ease(span[i:j], 17, 36))
            steady = weight > .45
            if steady.sum() < 8:
                continue
            part = slice(a+i, a+j)
            contour = slow[i:j]
            center = np.median(contour[steady])
            # Don't mistake a long, slow glissando for a drifting vowel.
            if np.ptp(contour[steady]) > 85:
                continue
            guide = None
            if reference is not None:
                ref = reference[part][steady]
                valid = ref[np.isfinite(ref)]
                if len(valid) >= .8*len(ref):
                    median = np.median(valid)
                    if abs(median-center) < 70 and np.median(np.abs(valid-median)) < 38:
                        guide = median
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
    return confidence * np.clip(goal-center, -40, 40)


def _prepare(f0, reference, tune, stability, vibrato, repair, *, require_guide=False):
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
        _repair(pitch, guide, repairs, require_guide=require_guide)
        target[repairs] = 440*np.exp2(pitch[repairs]/1200)
    return pitch, guide, target, repairs


def plan_pitch(f0, reference=None, tune=35, stability=40, vibrato=90, repair=True):
    """Return target Hz and a mask for localized re-rendering, one frame per 10 ms.

    The optional, time-aligned reference must already include any octave shift.
    Strengths are percentages. Vibrato controls protection (100 preserves it).
    """
    pitch, guide, target, repairs = _prepare(f0, reference, tune, stability, vibrato, repair)
    if not tune and not stability and vibrato == 100:
        return target, repairs

    notes = list(_holds(pitch, guide))
    tuning = _tuning(notes)
    for part, contour, weight, center, ref in notes:
        pull = tune/100 * _pull(center, ref, tuning)
        # Drift correction needs a longer hold than center correction.
        baseline = ndimage.gaussian_filter1d(contour, 8., mode="reflect")
        drift = stability/100 * _ease(len(contour), 30, 65) * (center-baseline)
        soften = .45*(1-vibrato/100) * (contour - pitch[part])
        cents = weight * np.clip(pull + drift + soften, -40, 40)
        target[part] *= np.exp2(cents/1200)
    return target, repairs


def plan_auto_pitch(f0, reference, tune=45, stability=40, vibrato=98, repair=True):
    """Use agreement between the two RMVPE tracks to gate individual note edits.

    Return a separate protection mask so the pitch shifter cannot extend its
    overlap windows into a dropout, attack or ornament. Re-singing requires a
    reliable reference even for a two-frame octave jump.
    """
    pitch, guide, target, repairs = _prepare(
        f0, reference, tune, stability, vibrato, repair, require_guide=True)
    notes = list(_holds(pitch, guide))
    tuning = _tuning([note for note in notes if note[-1] is not None])
    protected = np.isfinite(pitch)
    for part, contour, weight, center, ref in notes:
        if ref is None:
            continue
        # Reject isolated tracking errors and taper edits on both sides. A
        # guide gap is never filled in the actual pitch being rendered.
        raw = pitch[part]
        original = guide[part]
        good = np.isfinite(original) & (np.abs(original - raw) < 85) & ~repairs[part]
        if good.sum() < 12:
            continue
        safe = ndimage.minimum_filter1d(good, 7, mode='constant')
        support = ndimage.uniform_filter1d(good.astype(float), 15, mode='constant')
        positions = np.flatnonzero(good)
        aligned = np.interp(np.arange(len(raw)), positions, original[good])
        smooth = ndimage.gaussian_filter1d(aligned, 8., mode='nearest')
        span = ndimage.maximum_filter1d(smooth, 35) - ndimage.minimum_filter1d(smooth, 35)
        confidence = (weight * safe * _ease(support, .65, 1.) *
                      _ease(len(raw), 18, 42) * (1 - _ease(span, 18, 42)) *
                      (1 - _ease(abs(center-ref), 45, 70)))
        protected[part] = confidence < .05

        # Leave a dead band at an already good centre. A reliable larger
        # mismatch warrants more correction, with a 40-cent hard limit.
        pull = _pull(center, ref, tuning)
        strength = _ease(abs(pull), 3, 11) * (.85 + .35*_ease(abs(center-ref), 6, 28))
        correction = pull * min(1., strength * tune/100)
        # Keep expressive drift shared with the guide. Only reduce excess
        # drift in the take, never impose motion on a straight note.
        drift = ndimage.gaussian_filter1d(contour, 8.) - center
        shared = ndimage.gaussian_filter1d(smooth, 8.) - ref
        excess = drift - np.clip(shared, np.minimum(drift, 0), np.maximum(drift, 0))
        correction -= stability/100 * _ease(len(raw), 30, 65) * excess
        correction += .45*(1-vibrato/100) * (contour - raw)
        cents = np.where(protected[part], 0., confidence * np.clip(correction, -40, 40))
        target[part] *= np.exp2(cents/1200)

    protected &= ~repairs
    return target, repairs, protected, len(notes)
