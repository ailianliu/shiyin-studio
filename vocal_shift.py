"""Small, pitch-synchronous edits on isolated voiced regions at fixed duration."""
from functools import lru_cache

import numpy as np
from scipy import ndimage


@lru_cache(maxsize=768)
def _window(radius):
    return np.hanning(2*radius+1).astype('float32')


def _marks(hz, rate, samples, displacement=0.):
    # Integrate the linearly interpolated 10 ms pitch curve. Invert at whole
    # periods, keeping sub-sample accuracy until placing each grain.
    pos = np.arange(samples, dtype=np.float64)
    freq = np.interp(pos, np.arange(len(hz))*(rate//100), hz)
    phase = np.cumsum(freq/rate)
    phase -= phase[0]
    marks = np.interp(np.arange(1+displacement, phase[-1], 1.), phase, pos)
    return marks, phase[-1]


def _shift(x, rate, hz, target):
    """TD-PSOLA. Move whole windowed periods, never resample the formants."""
    source, cycles = _marks(hz, rate, len(x))
    dest, total = _marks(target, rate, len(x))
    if min(len(source),len(dest)) < 5:
        return x
    # Split residual phase between the two joins. This avoids meeting the
    # dry track a half period out of phase at the trailing crossfade.
    mismatch = total - cycles
    residual = mismatch - round(mismatch)
    if abs(residual) > .001:
        dest, _ = _marks(target, rate, len(x), residual/2)
    ix = np.searchsorted((source[1:] + source[:-1])*.5, dest)
    left = np.diff(source)
    radius = np.rint(np.maximum(np.r_[left[0],left],np.r_[left,left[-1]])).astype(int)
    out = np.zeros_like(x)
    weights = np.zeros_like(x)
    # Round the destination only. Carry the difference as a fractional
    # source delay, so rounding error cannot wobble the high harmonics.
    centres = np.rint(dest).astype(int)
    pos = source[ix]+(centres-dest)
    start = np.floor(pos).astype(int)
    t = pos-start
    coeff = np.stack((-t*(t-1)*(t-2)/6, (t+1)*(t-1)*(t-2)/2,
                      -(t+1)*t*(t-2)/2, (t+1)*t*(t-1)/6),axis=1).astype('float32')
    for s, d, r, c in zip(start,centres,radius[ix],coeff):
        a = min(r, s-1, d)
        b = min(r+1, len(x)-s-2, len(x)-d)
        if b+a<=0:
            continue
        w = _window(r)[r-a:r+b]
        weights[d-a:d+b] += w
        grain = (x[s-a-1:s+b-1]*c[0] + x[s-a:s+b]*c[1] +
                 x[s-a+1:s+b+1]*c[2] + x[s-a+2:s+b+2]*c[3])
        out[d-a:d+b] += grain*w
    # Never expose a partial grain or alter an unvoiced neighbour.
    out /= np.maximum(weights, .01)
    fade = min(len(x)//2, max(rate//100, int(2.5*max(radius))))
    alpha = np.clip((weights-.15)*2, 0, 1)
    ramp = _window(fade)[:fade]
    alpha[:fade] *= ramp
    alpha[-fade:] *= ramp[::-1]
    return x + (out-x)*alpha


def shift_notes(samples, rate, f0, target, blocked):
    """Skip inaudibly small edits and exclude unvoiced / re-sung frames."""
    result = samples.copy()
    hop = rate//100
    usable = (f0 >= 55) & (f0 <= 1100) & (target > 0) & ~blocked
    change = np.zeros(len(f0))
    change[usable] = np.abs(1200*np.log2(target[usable]/f0[usable]))
    usable &= change <= 41
    changed = usable & (change >= 1.5)
    # A little unmodified context on either side for the overlap windows.
    regions = ndimage.maximum_filter1d(changed, 11, mode='constant') & usable
    bounds = np.flatnonzero(np.diff(np.r_[False,regions,False])).reshape(-1,2)
    applied = np.zeros_like(usable)
    for a, b in bounds:
        if b-a < 10 or changed[a:b].sum() < 4:
            continue
        span = slice(a*hop, b*hop)
        result[span] = _shift(samples[span],rate,f0[a:b],target[a:b])
        applied[a:b] = changed[a:b]
    return result, applied
