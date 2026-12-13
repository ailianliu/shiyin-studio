"""Gentle local gain automation for a time-aligned, monophonic vocal.

Control frames are 10 ms. The f0 mask separates two disjoint edits: balance
the sung portions, and soften only likely inhales in gaps before a phrase.
No EQ, global normalization or time shifting is applied here.
"""
import numpy as np
from scipy import fft, ndimage


def _frame_db(samples, hop):
    n, tail = divmod(len(samples), hop)
    frames = samples[:n * hop].reshape(n, hop)
    energy = np.einsum('ij,ij->i', frames, frames) / hop
    if tail:
        energy = np.append(energy, np.mean(samples[-tail:] ** 2))
    if not np.isfinite(energy).all():
        raise ValueError("精修人声含有无效采样点。")
    return 10 * np.log10(np.maximum(energy, 1e-14)).astype(np.float64)


def _ride(db, voiced, local_peak, strength):
    # Ignore very faint tails and any pitched bleed during instrumental breaks.
    weight = voiced * np.clip((db - np.maximum(-76, local_peak - 29)) / 10, 0, 1)

    def mean_over(sigma):
        support = ndimage.gaussian_filter1d(weight, sigma, mode='constant', truncate=3)
        total = ndimage.gaussian_filter1d(db * weight, sigma, mode='constant', truncate=3)
        return total / np.maximum(support, 1e-9)

    # Correct short-term deviations, not the vocal's overall dynamics. Average
    # only sung frames so pauses do not pull the surrounding words down.
    delta = mean_over(39) - mean_over(4.5)
    outside = np.sign(delta) * np.maximum(np.abs(delta) - 1, 0)
    ride = np.clip(.62 * outside, -5, 4) * weight
    return ndimage.gaussian_filter1d(ride, 2.5) * weight * (strength / 100)


def _airy_frames(samples, hop, eligible):
    # Inspect only quiet unvoiced frames. At 10 ms per FFT each bin spans
    # 100 Hz. Reject tonal remnants, bass, and treble-dominated fricatives.
    airy = np.zeros_like(eligible)
    frames = samples[:len(samples) // hop * hop].reshape(-1, hop)
    ids = np.flatnonzero(eligible[:len(frames)])
    window = np.hanning(hop).astype('float32')
    for start in range(0, len(ids), 512):
        ix = ids[start:start + 512]
        power = np.abs(fft.rfft(frames[ix] * window)) ** 2
        total = power[:, :111].sum(axis=1)
        middle = power[:, 3:45].sum(axis=1)
        body = power[:, 5:22].sum(axis=1)
        # Effective number of occupied bands, robust to low-level noise around
        # one strong harmonic. No need to reconstruct audio from the spectrum.
        spread = middle ** 2 / np.maximum((power[:, 3:45] ** 2).sum(axis=1), 1e-30)
        airy[ix] = ((spread > 6) & (middle > .3 * total) & (body > .09 * total)
                    & (power[:, :3].sum(axis=1) < .24 * total))
    return airy


def _inhales(samples, hop, db, voiced, local_peak):
    # A breath should lead into a new phrase. Exclude attacks and releases,
    # even if a consonant shares the breath's noise spectrum.
    guarded = ndimage.maximum_filter1d(voiced, 15, mode='constant')
    relative = db - local_peak
    eligible = ~guarded & (relative > -38) & (relative < -9) & (db > -76)
    airy = _airy_frames(samples, hop, eligible)
    mask = ndimage.uniform_filter1d(airy.astype(float), 7, mode='constant') > .55
    mask &= ~guarded
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    attenuation = np.zeros_like(db)
    for start, end in edges.reshape(-1, 2):
        count = end - start
        if not 14 <= count <= 85 or voiced[end:end + 60].sum() < 6:
            continue
        if airy[start:end].mean() < .66 or relative[start:end].max() > -6:
            continue
        # Require a distinct swell relative to the surrounding pause. Stationary
        # room noise can otherwise look like a long inhale between sung words.
        vicinity = slice(max(0, start - 8), end + 8)
        quiet = ~voiced[vicinity] & (db[vicinity] < np.median(db[start:end]) - 4)
        if quiet.sum() < 3:
            continue
        # Cosine ramps, fully inside the gap; never cut a breath to silence.
        fade = np.minimum(np.arange(1, count + 1), np.arange(count, 0, -1))
        attenuation[start:end] = .5 - .5 * np.cos(np.pi * np.minimum(1, fade / 6))
    return attenuation


def _apply(samples, hop, gain_db):
    # Gain at a boundary touching an untouched frame is exactly unity. This
    # prevents changes leaking into consonants or Hann-like dips at block seams.
    edges = np.r_[gain_db[0], (gain_db[:-1] + gain_db[1:]) / 2, gain_db[-1]]
    edges[1:-1][(gain_db[:-1] == 0) | (gain_db[1:] == 0)] = 0
    gain = np.power(10., edges / 20).astype('float32')
    ramp = np.arange(hop, dtype='float32') / hop
    output = np.empty_like(samples)
    for start in range(0, len(gain_db), 512):
        points = gain[start:start + 513]
        values = points[:-1, None] + np.diff(points)[:, None] * ramp
        span = slice(start * hop, (start + 512) * hop)
        output[span] = samples[span] * values.ravel()[:len(samples[span])]
    return output


def apply_levels(samples, rate, f0, level, breath, measure=slice(None)):
    """Return a new float32 mono track and edit statistics. Strengths are 0–100."""
    x = np.asarray(samples, dtype='float32')
    pitch = np.asarray(f0)
    hop = int(rate // 100)
    if (x.ndim != 1 or rate < 16000 or rate % 100 or
            pitch.shape != ((len(x) + hop - 1) // hop,) or not np.isfinite(pitch).all()):
        raise ValueError("精修需要单声道人声及对应的每 10 毫秒音高。")
    if not (0 <= level <= 100 and 0 <= breath <= 100):
        raise ValueError("力度平衡和呼吸声弱化的范围为 0 到 100。")
    report = dict(breath_seconds=0., level_peak_db=0.)
    if not len(x) or not (level or breath):
        return x.copy(), report

    db = _frame_db(x, hop)
    voiced = (pitch > 0) & (db > -76)
    if not voiced.any():
        return x.copy(), report
    local_peak = ndimage.maximum_filter1d(np.where(voiced, db, -140.), 201)
    gain_db = np.zeros_like(db)
    if level:
        gain_db = _ride(db, voiced, local_peak, level)
        report['level_peak_db'] = round(float(np.max(np.abs(gain_db[measure]))), 2)
    if breath:
        inhale = _inhales(x, hop, db, voiced, local_peak)
        gain_db -= inhale * (8 * breath / 100)
        report['breath_seconds'] = float(np.count_nonzero(inhale[measure])) / 100
    return _apply(x, hop, gain_db), report
