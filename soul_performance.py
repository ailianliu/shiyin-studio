"""Reshape a monophonic F0 track before synthesis, without changing its timing."""

from numbers import Integral, Real

import numpy as np
from scipy import ndimage


def _ease(x, lo, hi):
    u = np.clip((x - lo) / (hi - lo), 0., 1.)
    return u*u*(3 - 2*u)


def _runs(mask):
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return zip(edges[::2], edges[1::2])


def _vibrato(pitch, steady, depth, fps, offset):
    """Add a slowly varying vibrato only where the singer left space for one."""
    change = np.zeros_like(pitch)
    if fps < 20:  # Avoid synthesizing an undersampled oscillation.
        return change
    for start, end in _runs(steady > .55):
        if end - start < .5 * fps:
            continue
        t = np.arange(end-start)/fps
        # Deterministic per-note variation, independent of global random state.
        seed = 1.71*(offset+start)/fps + pitch[start]*.016
        growth = _ease(t, .22, .78) * _ease(t[::-1], 0, .085)
        speed = (5.18 + .18*np.sin(seed) + .17*np.sin(2.8*t + seed)
                 + .09*np.sin(6.7*t - seed) + .12*growth)
        phase = seed + (2*np.pi/fps)*np.cumsum(speed)
        width = 25 * (1 + .13*np.sin(4.1*t + seed) + .065*np.sin(1.3*t - seed))
        wave = np.sin(phase) + .04*np.sin(2*phase + .4)
        # Never superimpose a strong second oscillator on existing vibrato.
        space = 1 - _ease(depth[start:end], 3., 13.)
        change[start:end] = wave * width * growth * space
    return change


def _shape_run(pitch, fps, offset, expressive):
    """Estimate note centres in cents, suppressing motion at two time scales."""
    def smooth(x, seconds):
        return ndimage.gaussian_filter1d(x, seconds*fps, mode="nearest")

    fine = smooth(pitch, .013)
    centre = smooth(fine, .060)
    # Glides can be either short and fast or sustained and slow. Avoid retuning
    # either, including the small portamento between consecutive sung notes.
    width = 2*round(.075*fps) + 1
    spread = (ndimage.maximum_filter1d(centre, width, mode="nearest")
              - ndimage.minimum_filter1d(centre, width, mode="nearest"))
    pos = np.arange(len(pitch))
    radius = round(.16*fps)
    travel = np.abs(centre[np.minimum(pos+radius, len(pitch)-1)]
                    - centre[np.maximum(pos-radius, 0)])
    hold = (1-_ease(spread, 12, 43)) * (1-_ease(travel, 19, 55))
    hold = smooth(hold, .016)
    edges = _ease(np.minimum(pos, pos[::-1])/fps, .01, .075)

    # Rough peak depth of the oscillation around the note centre. Its energy
    # also reduces the pitch pull on undulating notes and sung phrase endings.
    depth = np.sqrt(2*smooth((fine-centre)**2, .09))
    existing = _ease(depth, 6., 16.)
    # Smooth periodic attraction toward semitones with A4 = 440 Hz. No rounding
    # discontinuity at the midpoint between two adjacent notes.
    pull = -14*np.sin(2*np.pi*centre/100) * (1 - .85*existing)
    delta = .84*(fine-pitch) + pull
    if expressive:
        delta = .74*delta + _vibrato(pitch, hold, depth, fps, offset)
    return np.clip(delta, -42., 42.) * hold * edges


def shape_pitch(hz, style="original", strength=50, fps=100):
    """Return a new float32 F0 vector. Zero and negative unvoiced markers stay put.

    'steady' gently steadies held notes. 'expressive' additionally develops
    vibrato on sustained vowels. Strength is an integer percentage.
    """
    if style not in ("original", "steady", "expressive"):
        raise ValueError("演唱风格应为 original、steady 或 expressive。")
    if isinstance(strength, bool) or not isinstance(strength, Integral) or not 0 <= strength <= 100:
        raise ValueError("演唱强度应为 0 到 100 之间的整数。")
    if isinstance(fps, bool) or not isinstance(fps, Real) or not np.isfinite(fps) or fps <= 0:
        raise ValueError("音高曲线的帧率必须为有限正数。")
    out = np.array(hz, dtype=np.float32, copy=True)
    if out.ndim != 1 or not np.isfinite(out).all():
        raise ValueError("音高曲线应为一维且不含无效数值。")
    if style == "original" or not strength or not len(out):
        return out
    fps = float(fps)
    voiced = out > 0
    pitch = np.zeros(len(out), dtype=np.float64)
    pitch[voiced] = 1200*np.log2(out[voiced].astype(np.float64)/440)
    # No filtering across breaths, octave jumps or large interval boundaries.
    # Isolated tracking spikes remain isolated instead of bending their neighbours.
    boundaries = (voiced[1:] != voiced[:-1]) | (np.abs(np.diff(pitch)) > 380)
    cuts = np.r_[0, np.flatnonzero(boundaries)+1, len(out)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        if not voiced[a] or b-a < .15*fps:
            continue
        delta = _shape_run(pitch[a:b], fps, a, style == "expressive")
        out[a:b] *= np.exp2(delta * (strength/120000.))
    return out
