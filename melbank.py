"""Area-normalized triangular filters for the two fixed RVC spectrograms."""
import numpy as np


def mel(*, sr, n_fft, n_mels, fmin=0., fmax=None, htk=False):
    lo, hi = np.array([fmin, fmax or sr / 2], dtype=float)
    if htk:
        points = np.geomspace(700 + lo, 700 + hi, n_mels + 2) - 700
    else:
        step = np.log(6.4) / 27

        def scale(f):
            return f * .015 if f <= 1000 else 15 + np.log(f / 1000) / step

        m = np.linspace(scale(lo), scale(hi), n_mels + 2)
        points = np.where(m <= 15, m / .015, 1000 * np.exp((m - 15) * step))
    grid = np.fft.rfftfreq(n_fft, 1 / sr)
    delta = np.diff(points)[:, None]
    up = (grid - points[:-2, None]) / delta[:-1]
    down = (points[2:, None] - grid) / delta[1:]
    return (np.clip(np.minimum(up, down), 0, 1) * 2 / (delta[:-1] + delta[1:])).astype('float32')
