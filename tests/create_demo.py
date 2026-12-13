"""Render an original instrumental, synthetic vowel line and exact stereo sum.

No singer, samples, external soundfonts or model weights are used. Re-run with
python tests/create_demo.py to regenerate all three 44.1 kHz PCM fixtures.
"""

from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile


SR = 44100
BEAT = 60 / 104
N = 29 * SR
TAU = np.pi * 2
RNG = np.random.default_rng(508)
OUTPUT = Path(__file__).resolve().parents[1] / "demo"

# Root (bass) and close electric piano voicing, D major.
CHORDS = [
    (43, [54, 59, 62, 69]), (45, [52, 57, 61, 66]),
    (42, [52, 57, 61, 69]), (35, [54, 57, 62, 66]),
    (40, [55, 59, 62, 66]), (45, [55, 59, 61, 64]),
    (38, [54, 57, 61, 64]), (42, [50, 57, 59, 66]),
    (43, [54, 59, 62, 69]), (45, [52, 57, 61, 66]),
    (35, [54, 57, 62, 66]), (38, [54, 57, 62, 64]),
]

# Each group is a bar. Entries are onset and duration in beats, MIDI, phonemes.
TOPLINE = [
    [(.5, .48, 59, "lu"), (1, .46, 62, "mi"), (1.5, 1.21, 66, "na"),
     (2.75, .46, 64, "le"), (3.25, .71, 62, "yo")],
    [(0, .69, 61, "wa"), (.75, .45, 59, "yi"), (1.25, .65, 61, "la"),
     (2, 1.58, 64, "o")],
    [(0, .42, 61, "si"), (.5, .47, 64, "le"), (1, .46, 66, "ni"),
     (1.5, 1.21, 69, "ya"), (2.75, .47, 69, "ha"), (3.25, .66, 66, "lo")],
    [(0, .71, 64, "me"), (.75, .4, 62, "ya"), (1.25, 1.95, 59, "u")],
    [(0, .7, 59, "su"), (.75, .43, 62, "le"), (1.25, .67, 64, "na"),
     (2, .48, 62, "yi"), (2.5, .9, 59, "la"), (3.5, .44, 57, "o")],
    [(0, .94, 61, "we"), (1, .48, 64, "la"), (1.5, .94, 69, "a"),
     (2.5, .48, 67, "ye"), (3, .91, 64, "lo")],
    [(0, .95, 66, "na"), (1, .45, 64, "le"), (1.5, 1.96, 62, "ei")],
    [(.25, .47, 57, "mu"), (.75, .47, 59, "na"), (1.25, .68, 62, "li"),
     (2, 1.46, 66, "yo")],
    [(0, .45, 67, "sa"), (.5, .47, 69, "li"), (1, 1.44, 71, "ya"),
     (2.5, .45, 69, "a"), (3, .92, 66, "lei")],
    [(0, .47, 64, "na"), (.5, .45, 61, "ni"), (1, .46, 64, "yo"),
     (1.5, 1.52, 69, "wa"), (3.25, .71, 66, "yi")],
    [(0, .93, 62, "ma"), (1, .48, 64, "ye"), (1.5, 1.17, 66, "a"),
     (2.75, .47, 64, "lo"), (3.25, .66, 61, "u")],
    [(0, 3.18, 62, "nao")],
]


def times(seconds):
    return np.arange(round(seconds * SR)) / SR


def hz(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def envelope(t, rise, fall):
    return np.sin(np.minimum(1, t / rise) * np.pi / 2) ** 2 * np.sin(
        np.minimum(1, (t[-1] - t) / fall) * np.pi / 2
    ) ** 2


def rms(x):
    return np.sqrt(np.mean(x ** 2))


def put(bus, start, x, pan=0.0):
    i = round(start * SR)
    section = bus[max(0, i):max(0, i + len(x))]
    section += x[max(0, -i):max(0, -i) + len(section), None] * np.sqrt([1 - pan, 1 + pan])


def filtered_noise(t, low, high):
    sos = signal.butter(2, [low, high], btype="bandpass", fs=SR, output="sos")
    x = signal.sosfilt(sos, RNG.normal(size=len(t)))
    return x / rms(x)


def ambience(x, seconds, wet):
    mono = x.mean(axis=1)
    t = times(seconds)
    for ch in (0, 1):
        ir = filtered_noise(t, 390, 5800) * np.exp(-6.9 * t / seconds)
        ir *= np.clip((t - .023) * 45, 0, 1)
        tail = signal.fftconvolve(mono, ir)[:N]
        x[:, ch] += wet * rms(mono) * tail / rms(tail)


def backing():
    keys, low, kit = (np.zeros((N, 2)) for _ in range(3))
    for bar, (root, notes) in enumerate(CHORDS):
        start = bar * 4 * BEAT
        last = bar == 11
        # Tine piano with a soft hammer attack. Strum slightly from low to high.
        for offset, vel in [(0, 1), (2.5, .61)] if not last else [(0, 1)]:
            for j, note in enumerate(notes):
                t = times(3.4 if last else 1.49 if offset == 0 else .94)
                p = TAU * hz(note + RNG.normal() * .022) * t
                tone = np.sin(p + .26 * np.exp(-9*t) * np.sin(p*3.01))
                tone += .23 * np.sin(2.002*p) * np.exp(-1.8*t)
                tone += .12 * np.sin(3.998*p) * np.exp(-3*t)
                tone *= envelope(t, .009, .23) * (.6*np.exp(-1.5*t) + .4*np.exp(-.64*t))
                put(keys, start + offset*BEAT + .014*j, .31*vel*tone, (-.53, .38, -.23, .56)[j])
        # Bell-like plucked upper voices answering the singer on the offbeats.
        for j, pick in enumerate([1, 3, 2, 0] if not last else [2, 3]):
            t = times(1.45)
            p = TAU * hz(notes[pick] + 12) * t
            tone = np.sin(p) + .32*np.sin(2.004*p) + .12*np.sin(3.011*p)
            tone *= np.exp(-5*t) * envelope(t, .004, .19)
            put(keys, start + (j+.53)*BEAT, (.17 if j % 2 else .12)*tone, (-1)**j*.64)
            put(keys, start + (j+1.28)*BEAT, .045*tone, (-1)**(j+1)*.62)
        for off, dur, midi in ([(0, 1.4, root), (1.5, .47, root+12),
                               (2, .99, root), (3.43, .47, root+7)]
                               if not last else [(0, 3.7, root)]):
            t = times(dur*BEAT)
            p = TAU * hz(midi) * (t + .0015 * (1-np.exp(-42*t)))
            z = np.sin(p) + .33*np.sin(2*p) + .17*np.sin(3*p)*np.exp(-4*t)
            put(low, start + off*BEAT, z * envelope(t, .018, .078) * np.exp(-.8*t))
        for off in ([0] if last else [0, 1.5, 2.75] if bar % 2 else [0, 2, 3.5]):
            t = times(.45)
            p = TAU*(52*t + 3.25*(1-np.exp(-40*t)))
            kick = np.tanh(1.5*np.sin(p))*np.exp(-9*t)
            kick += .17*filtered_noise(t, 1500, 5300)*np.exp(-250*t)
            put(kit, start+off*BEAT, kick*envelope(t, .001, .04))
        if last:
            continue
        for beat in (1, 3):
            t = times(.32)
            clap = .17*filtered_noise(t, 1020, 9200)*np.exp(-19*t)
            clap += .34*np.sin(TAU*202*t)*np.exp(-24*t)
            put(kit, start + beat*BEAT + .009, clap*envelope(t, .001, .045))
            for side in (-1, 1):
                tap = filtered_noise(t, 850, 3900)*np.exp(-31*t)
                put(kit, start + beat*BEAT + .021 + .009*side, .105*tap*envelope(t, .002, .04), .7*side)
        for i in range(8):
            t = times(.28)
            v = .073 if i%2 else .037
            hat = filtered_noise(t, 6500, 15700)*np.exp((-24 if i==7 else -47)*t)
            put(kit, start + i*BEAT/2 + (i%2)*.012, v*hat*envelope(t, .001, .026), .35)
    ambience(keys, 1.5, .26)
    return np.tanh(.69*keys/rms(keys) * .35 + .21*low/rms(low) + .18*kit/rms(kit))


# Formant centre frequencies and relative levels, including transitional
# consonants. The partial amplitudes are evaluated every 3 ms then interpolated.
FORMANTS = {
    "a": ([790, 1240, 2800, 3540, 4850], [1, .57, .19, .067, .025]),
    "e": ([515, 2070, 2860, 3550, 4780], [1, .38, .17, .09, .025]),
    "i": ([335, 2390, 3080, 3850, 4890], [1, .21, .15, .046, .02]),
    "o": ([540, 930, 2760, 3510, 4820], [1, .55, .12, .037, .018]),
    "u": ([370, 795, 2580, 3400, 4770], [1, .31, .07, .027, .012]),
    "l": ([400, 1200, 2660, 3570, 4600], [.8, .3, .08, .03, .015]),
    "n": ([310, 1550, 2400, 3230, 4400], [.85, .12, .07, .021, .01]),
    "m": ([285, 1010, 2360, 3120, 4300], [.88, .09, .047, .016, .008]),
}


def syllable(midi, phones, duration, previous):
    t = times(duration)
    # Small scoops, a little intonation drift and delayed vibrato.
    start = -.72 if previous is None else (previous - midi) * .52
    pitch = midi + start * np.exp(-(t/.043)**2)
    pitch += RNG.uniform(-.125, .125) * np.exp(-3*t)
    pitch += (.035 + .155*np.clip((t-.11)*4, 0, 1))*np.sin(TAU*t*RNG.uniform(5, 5.8))
    pitch += .028 * np.interp(t, np.linspace(0, t[-1], 13), RNG.normal(size=13))
    pitch -= (.74 if duration>.7 else .26) * np.exp((t-t[-1])*21)
    f0 = hz(pitch)
    phase = TAU*np.cumsum(f0)/SR
    frames = np.arange(0, len(t), 128)
    tf = t[frames]
    z = phones.replace("y", "i").replace("w", "u").lstrip("sh")
    center, amplitude = (np.asarray(part)[None, :].astype(float) for part in FORMANTS[z[0]])
    for i, char in enumerate(z[1:]):
        early = i == 0 and (phones[0] in "lnmyw")
        blend = np.clip((tf-.036)/.055 if early else (tf/duration-.61)/.31, 0, 1)[:, None]
        c, a = FORMANTS[char]
        center = center*(1-blend) + c*blend
        amplitude = amplitude*(1-blend) + a*blend
    center = center * (RNG.uniform(.98, 1.022) + .013*np.sin(TAU*3.1*tf[:, None]))
    h = np.arange(1, 32)
    freqs = f0[frames, None] * h
    delta = (freqs[:, :, None] - center[:, None, :]) / [99, 124, 180, 230, 275]
    amps = np.sum(amplitude[:, None, :] / (1+delta**2), axis=-1)
    amps += .34/h**1.43
    amps /= np.sqrt(np.sum(amps**2, axis=1, keepdims=True))
    # A smoothed glottal pulse, with independent filtered aspiration.
    idx = np.arange(len(t))
    line = sum(np.sin(phase*k + .072*k**1.33)*np.interp(idx, frames, amp)
               for k, amp in zip(h, amps.T))
    line += .023*filtered_noise(t, 1250, 6400)*(1+.4*np.cos(phase))
    rise = .023
    if phones.startswith(("s", "h")):
        rise = .093
        hiss = filtered_noise(t, 4400 if phones[0] == "s" else 720, 9800)
        line = line*np.clip((t-.052)/.04, 0, 1) + .26*hiss*np.exp(-((t-.052)/.031)**2)
    elif phones.startswith(("m", "n", "l")):
        line *= .4 + .6*np.clip((t-.038)/.053, 0, 1)
    line *= envelope(t, rise, min(.18, duration*.21))
    line *= .9 + .075*np.sin(t*TAU*3.1) + .025*np.sin(t*TAU*5.4)
    return line*RNG.uniform(.89, 1.04)


def voice():
    bus = np.zeros((N, 2))
    prev, end = None, -1
    for bar, phrase in enumerate(TOPLINE):
        for offset, duration, midi, phonemes in phrase:
            onset = (bar*4+offset)*BEAT + RNG.uniform(-.009, .009)
            if onset - end > .20:
                t = times(.175)
                noise = filtered_noise(t, 900, 4700)
                put(bus, onset-.185, .049*noise*envelope(t, .092, .081))
            lead = syllable(midi, phonemes, duration*BEAT, prev if onset-end < .13 else None)
            put(bus, onset, lead)
            prev, end = midi, onset + duration*BEAT
    ambience(bus, 1.12, .115)
    return bus


def main():
    OUTPUT.mkdir(exist_ok=True)
    music, vocals = backing(), voice()
    music, vocals = music/rms(music), .83*vocals/rms(vocals)
    gain = .9*32767 / max(np.abs(x).max() for x in (music, vocals, music+vocals))
    music, vocals = np.rint(music*gain).astype(np.int32), np.rint(vocals*gain).astype(np.int32)
    for name, track in [("vocals", vocals), ("music", music), ("song", vocals+music)]:
        assert np.max(np.abs(track)) < 32767
        path = OUTPUT / (name+".wav")
        wavfile.write(path, SR, track.astype("<i2"))
        rate, y = wavfile.read(path)
        assert rate == SR and y.shape == (N, 2) and np.array_equal(track, y)
        samples = y / 32768.0
        print(f"{name}: {len(y)/rate:.1f}s | peak {20*np.log10(abs(samples).max()):.1f} dBFS"
              f" | RMS {20*np.log10(rms(samples)):.1f} dBFS | corr {np.corrcoef(samples.T)[0,1]:.3f}")


if __name__ == "__main__":
    main()
