"""Pitch-aware dynamic EQ for a dry vocal. No resynthesis or time shift."""
import numpy as np
from scipy import fft, ndimage


def _ramp(x, lo, hi):
    a = np.clip((x - lo) / (hi - lo), 0., 1.)
    return a * a * (3 - 2 * a)


def _db(power):
    return 10 * np.log10(np.maximum(power, 1e-16))


def _drive(ratio, gate, threshold, limit):
    # A local reference follows the timbre of this singer. Allow a stronger
    # persistent excess to trigger on its own, e.g. a sustained whistle.
    weight = gate[:, None]
    support = ndimage.uniform_filter1d(weight, 201, axis=0, mode='constant')
    ref = ndimage.uniform_filter1d(np.maximum(ratio, threshold - 10) * weight,
                                   201, axis=0, mode='constant')
    excursion = ratio - ref / np.maximum(support, 1e-8)
    allowance = 7 * _ramp(excursion, 3., 10.)
    return np.clip(.6 * (ratio - threshold + allowance), 0., limit)


def _vowel_gate(power, freq, pitch, hop):
    # Do not let fricatives, inhalations or the ends of words drive the EQ.
    # The smoother and a guard of two hops keep edits inside voiced spans.
    body = power[:, 3:97].sum(axis=1) + 1e-16  # 75–2400 Hz at 25 Hz/bin
    db = _db(body / (3 * hop * hop))
    voiced = (pitch >= 55) & (pitch <= 1100) & (db > -72)
    peak = ndimage.maximum_filter1d(np.where(voiced, db, -120.), 121)
    gate = voiced * _ramp(db, np.maximum(-72., peak - 32.), np.maximum(-63., peak - 23.))
    # A pitch estimate can persist into a breath. Require some energy near
    # the first eight partials to distinguish a vowel from broadband hiss.
    mid = freq[None, 3:97]
    multiple = np.clip(np.rint(mid / np.maximum(pitch[:, None], 1.)), 1, 8)
    near = 1 - _ramp(np.abs(multiple * pitch[:, None] - mid), 25., 50.)
    tonal = np.einsum('ij,ij->i', power[:, 3:97], near) / body
    gate *= _ramp(tonal, .26, .49)
    gate = ndimage.minimum_filter1d(gate, 5, mode='constant')
    gate *= ndimage.gaussian_filter1d(gate, 2., mode='constant')

    return gate, body


def _controls(power, freq, pitch, gate, body):
    def smooth(values):
        strength = values * gate[:, None]
        return ndimage.gaussian_filter1d(strength, 2.2, axis=0, mode='constant') * gate[:, None]

    # Overlapping bell curves spread edits smoothly across bins. A narrow
    # peak dominating its neighbours gets more weight than broad vowel colour.
    centres = np.arange(2650., 5201., 250., dtype='float32')
    bell = 1 - _ramp(np.abs(freq[None, :] - centres[:, None]), 0., 500.)
    bands = np.einsum('ij,kj->ik', power, bell)
    fraction = bands / (power[:, 86:229].sum(axis=1)[:, None] + 1e-16)
    isolation = .25 + .75 * _ramp(fraction, .27, .75)
    ratio = _db(bands / body[:, None])
    high = smooth(_drive(ratio, gate, -7., 4.8) * isolation)
    cuts = np.zeros_like(power)
    for gain, shape in zip(high.T, bell):
        np.maximum(cuts, gain[:, None] * shape, out=cuts)
    # Avoid cutting the core vowel harmonics of high singers.
    start = np.maximum(2350., 3 * pitch[:, None])
    cuts *= _ramp(freq[None, :], start, start + 550.)

    # Excess low-mid energy can bury consonants. Follow the source pitch
    # with a moving exclusion around the fundamental, including its main lobe.
    low_freq = freq[:20]
    shape = _ramp(low_freq, 125., 210.) * (1 - _ramp(low_freq, 340., 475.))
    mud = shape * _ramp(np.abs(low_freq[None, :] - pitch[:, None]), 50., 115.)
    bass = np.einsum('ij,ij->i', power[:, :len(low_freq)], mud)
    ratio = _db(bass / np.maximum(body - bass, 1e-16))
    low = smooth(_drive(ratio[:, None], gate, 5., 3.2)) * mud
    cuts[:, :len(low_freq)] = low
    return cuts


def _range_gains(power, freq, pitch, gate, center_hz):
    """Smooth, pitch-following EQ in dB. No octave doubling or synthetic partials."""
    # Use the selected voice version's median singing pitch, not the local
    # melody, so an excerpt and a whole-song render use the same thresholds.
    notes = 12 * np.log2(np.maximum(pitch, 1.) / center_hz)
    low = 1 - _ramp(notes, -5., -.25)
    high = _ramp(notes, 2.5, 8.)
    total = power[:, 3:].sum(axis=1) + 1e-12

    def envelope(weight, gain):
        return gate * ndimage.gaussian_filter1d(gate*weight*gain, 3., mode='constant')

    def partial(k):
        distance = np.abs(freq[None, :] - k*pitch[:, None])
        width = np.clip(.32*pitch, 42., 90.)[:, None]
        return 1 - _ramp(distance, 13., width)

    # If the fundamental already dominates, add definition in the next
    # partials instead of amplifying rumble. Taper below the useful voice band.
    fundamental, second, third = partial(1), partial(2), partial(3)
    def strength(shape):
        return np.einsum('ij,ij->i',power,shape)/total

    bass = 1 - _ramp(strength(fundamental),.14,.63)
    warmth = 1 - _ramp(strength(second)+strength(third),.12,.57)
    low_eq = (envelope(low, .25 + 3.3*bass)[:,None]*fundamental +
              envelope(low, .6 + 2.4*warmth)[:,None]*(second + .52*third))
    low_eq *= _ramp(freq, 58., 90.) * (1-_ramp(freq, 540., 760.))

    # Support high vowels at their first two harmonics. Only reduce upper
    # midrange pressure when the energy there is high relative to the vowel.
    fullness = 1 - _ramp(strength(fundamental)+strength(second), .20, .82)
    high_eq = envelope(high,.45+1.9*fullness)[:,None]*(fundamental+.75*second)
    edge_shape = _ramp(freq, 950., 1650.) * (1-_ramp(freq,3500.,5300.))
    edge = _db((power @ edge_shape)/total)
    pressure = _ramp(edge,-13.,-3.)
    high_eq -= envelope(high,.45+2.75*pressure)[:,None]*edge_shape*(1-second)

    # Reduce diffuse high-frequency grain between harmonics, leaving voiced
    # overtones and the uncovered consonants intact.
    ratio = freq[None,:] / np.maximum(pitch[:,None],1.)
    between = _ramp(np.abs(ratio-np.rint(ratio)),.09,.36)
    fizz_shape = _ramp(freq,2200.,3800.) * (1-_ramp(freq,6500.,8000.))
    grain = _db(strength(between*fizz_shape))
    high_eq -= envelope(high,2.6*_ramp(grain,-36.,-15.))[:,None]*between*fizz_shape
    # Use a bounded gain correction on the same window to retain dynamics.
    gain = low_eq + high_eq
    after = np.einsum('ij,ij->i',power,10**(gain/10))
    delta = _db((after+1e-12)/(power.sum(axis=1)+1e-12))
    delta[~np.any(gain,axis=1)] = 0.
    gain -= (.74*np.clip(delta,-2.,2.))[:,None] * _ramp(freq,58.,90.) * (1-_ramp(freq,6500.,8000.))
    return np.clip(gain, -4., 3.5), low, high


def apply_tone(samples, rate, f0, amount, measure=slice(None), *, masks=None,
               range_tone=0, center_hz=180.):
    """Tame excessive resonances without moving pitch or changing duration.

    Control frames are 10 ms apart. For contextual processing, measure selects
    the frames to count in the report and does not affect the sound. If given,
    masks receives full-length boolean arrays for the two duration counters.
    """
    x = np.asarray(samples, dtype='float32')
    pitch = np.asarray(f0, dtype='float32')
    hop = int(rate // 100)
    if (x.ndim != 1 or rate < 16000 or rate % 100 or
            pitch.shape != ((len(x) + hop - 1) // hop,) or not np.isfinite(pitch).all()
            or not np.isfinite(x).all() or np.any(pitch < 0)):
        raise ValueError('音质修复需要单声道干声和每 10 毫秒对应的音高。')
    if not 0 <= amount <= 100:
        raise ValueError('音质修复强度应为 0 到 100。')
    if not 0 <= range_tone <= 100 or not 50 <= center_hz <= 1100:
        raise ValueError('高低音润色强度或音区参考无效。')
    report = dict(harsh_seconds=0., mud_seconds=0., tone_peak_db=0.)
    n = len(pitch)
    if masks is not None:
        masks.update(harsh=np.zeros(n, dtype=bool), mud=np.zeros(n, dtype=bool))
    if range_tone:
        report.update(low_seconds=0.,high_seconds=0.)
        if masks is not None:
            masks.update(low=np.zeros(n,dtype=bool),high=np.zeros(n,dtype=bool))
    if not (amount or range_tone) or n < 5 or not np.any(pitch):
        return x.copy(), report

    # The residual uses the original complex phase in each 40 ms frame.
    # Four overlapping periodic Hann windows sum to 1.5 when squared.
    window = np.hanning(4 * hop + 1)[:-1].astype('float32')
    padded = np.pad(x, (2 * hop, 2 * hop))
    blocks = np.lib.stride_tricks.sliding_window_view(padded, 4 * hop)[::hop][:n]
    bins = np.arange(321 if range_tone else 241, dtype='float32') * 25.
    spectrum = fft.rfft(blocks * window)
    power = np.abs(spectrum[:, :len(bins)]) ** 2
    gate, body = _vowel_gate(power,bins,pitch,hop)
    attenuation = _controls(power,bins,pitch,gate,body)
    attenuation *= amount / 100.
    # Skip negligible changes entirely. A soft knee prevents audible gating.
    attenuation *= _ramp(attenuation, .02, .10)
    if not range_tone and not np.any(attenuation):
        return x.copy(), report
    harsh = np.any(attenuation[:, 20:] >= .1, axis=1)
    mud = np.any(attenuation[:, :20] >= .1, axis=1)
    if masks is not None:
        masks.update(harsh=harsh, mud=mud)
    report['harsh_seconds'] = int(np.count_nonzero(harsh[measure])) / 100.
    report['mud_seconds'] = int(np.count_nonzero(mud[measure])) / 100.
    report['tone_peak_db'] = round(float(attenuation[measure].max(initial=0.)), 2)

    if range_tone:
        gain, low, high = _range_gains(power,bins,pitch,gate,center_hz)
        gain *= range_tone/100.
        active = np.max(np.abs(gain),axis=1) >= .1
        for name, region in [('low',low),('high',high)]:
            affected = active & (region>0)
            report[name+'_seconds'] = int(affected[measure].sum())/100.
            if masks is not None:
                masks[name] = affected
        attenuation = np.clip(attenuation-gain, -3.5, 6.)
    spectrum[:, :len(bins)] *= np.expm1(-np.log(10.) / 20 * attenuation)
    spectrum[:, len(bins):] = 0.
    edits = fft.irfft(spectrum) * (window / 1.5)
    # Each offset group contains disjoint windows. Summing non-overlapping
    # groups into a copy leaves silent or unedited samples bit-exact.
    for shift in range(4):
        group = edits[shift::4].reshape(-1)
        start = shift * hop
        padded[start:start + len(group)] += group
    return padded[2 * hop:2 * hop + len(x)].copy(), report
