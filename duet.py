"""Local two-singer separation, after backing removal and before conversion."""
from contextlib import ExitStack
import hashlib
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'duet' / 'male-female.ckpt'
MODEL_BYTES = 527_119_779
MODEL_SHA256 = '3cf11736d1b42a11ae55d8299316585921477dd2a671b24b663660846ca9861b'
INSTALL = '请先运行 setup_duet.ps1 安装或修复对唱分离模型，再选择「只换男声」。'


def ready():
    try:
        return MODEL_PATH.is_file() and MODEL_PATH.stat().st_size == MODEL_BYTES
    except OSError:
        return False


def verify():
    if not ready():
        raise ValueError(INSTALL)
    with MODEL_PATH.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != MODEL_SHA256:
            raise ValueError(INSTALL)


def paths(folder, take):
    return folder/f'male-{take}.wav', folder/f'female-{take}.wav'


def _protect(stereo, male):
    """Keep solo phrases intact when the other head contains only faint spill."""
    import numpy as np
    from scipy.ndimage import uniform_filter1d
    # One decision per 10 ms, with about 120 ms of context to avoid gating
    # individual consonants. Both channels must receive the same gain.
    hop = 441
    def power(x):
        frames = x.reshape(-1, hop * 2)
        energy = np.mean(frames**2, axis=1)
        return np.convolve(np.pad(energy, 6, mode='edge'), np.hanning(13)/6, mode='valid')

    female = stereo - male
    db = 10*np.log10((power(male)+1e-12)/(power(female)+1e-12))

    def ramp(x, floor, ceiling):
        t = np.clip((x-floor)/(ceiling-floor), 0., 1.)
        return t*t*(3-2*t)

    # A single loud syllable is weak evidence that the other singer stopped.
    # Consult the surrounding phrase as well as the local energy difference.
    direction = np.sign(db)
    magnitude = np.abs(db)
    short = uniform_filter1d(db.clip(-25,25), 65, mode='nearest')
    phrase = uniform_filter1d(db.clip(-25,25), 151, mode='nearest')
    local = np.maximum(ramp(magnitude,15,25),
                       ramp(short*direction,10,18)*ramp(magnitude,3,11))
    sustained = ramp(phrase*direction,8,17)*ramp(short*direction,4,13)*ramp(magnitude,3,6)
    gain = direction * (local + (1-local)*sustained)
    # Ignore momentary swaps on a consonant surrounded by a clear solo.
    stable = ramp(np.abs(phrase),12,18)*ramp(short*np.sign(phrase),10,14)
    gain = gain*(1-stable) + np.sign(phrase)*stable
    envelope = np.interp(np.arange(len(male)), np.arange(len(db))*hop+hop//2, gain)
    amount = envelope.astype('float32')[:, None]
    return male + np.maximum(amount, 0)*female + np.minimum(amount, 0)*male


def _check_tracks(male, female):
    import numpy as np
    import soundfile as sf

    def energy(path):
        with sf.SoundFile(path) as f:
            return sum(float(np.sum(x*x, dtype=np.float64))
                       for x in f.blocks(44100, dtype='float32')) / max(1, len(f)*f.channels)

    a, b = energy(male), energy(female)
    if a < max(1e-9, b*.002):
        raise ValueError('没能分出清晰的男声。请检查原人声，或换一首男女声更清楚的对唱。')
    if b < max(1e-9, a*.002):
        raise ValueError('没能可靠分出需要保留的女声。请检查原人声，独唱可选择「全部人声」。')


def separate(source, male, female, progress):
    """Write complementary 44.1 kHz stereo stems using bounded memory."""
    import soundfile as sf
    from separation import RATE, _split
    files = [Path(p).resolve() for p in (source, male, female)]
    if len(set(files)) != 3:
        raise ValueError('对唱分轨不能覆盖原人声。')
    progress(.01, '正在核验本机对唱模型')
    verify()
    import torch
    from vendor.separation.roformer import DuetSeparator
    with ExitStack() as stack:
        track = stack.enter_context(sf.SoundFile(source))
        if track.samplerate != RATE or track.channels != 2 or len(track) < RATE:
            raise ValueError('对唱分离需要至少 1 秒的 44.1 kHz 双声道人声。')
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if device == 'cpu':
            torch.set_num_threads(min(8, torch.get_num_threads()))
        progress(.04, '载入男女声分离模型')
        model = DuetSeparator(MODEL_PATH, device)
        sinks = [stack.enter_context(sf.SoundFile(p, 'w', RATE, 2, subtype='FLOAT', format='WAV'))
                 for p in files[1:]]
        # Reflected syllables at an exposed vocal onset can sound like a
        # different singer to this model. Give it silent context at the ends.
        _split(track, *sinks, lambda x: _protect(x, model.predict(x)), progress,
               '分离男声与女声', padding='constant')
    _check_tracks(male, female)
    progress(1., '已分离对唱，接下来只替换男声')
