"""Local, sample-count-preserving stereo pitch shifts for existing stems."""
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
import soundfile as sf


RATE = 44100
_PAD = RATE // 2
_FLAGS = ('-nostdin', '-hide_banner', '-loglevel', 'error')


def _run(exe, args, data=None):
    try:
        result = subprocess.run(
            [exe, *_FLAGS, *args], input=data, capture_output=True, check=True,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError('变调失败，请检查磁盘空间和本机 FFmpeg 的 rubberband 支持。') from exc
    return result.stdout


@lru_cache(maxsize=48)
def _latency(exe, effect):
    """Measure this build's signed delay. Internal impulses never enter the song."""
    # In FFmpeg's real-time mode the filter may preserve length while moving
    # attacks by 10-20 ms in either direction. Probe several window positions.
    marks = np.array([9813, 19243, 30174, 41444, 52773, 64771, 75102])
    probe = np.zeros((2*RATE, 2), dtype='<f4')
    probe[marks] = .5
    raw = _run(exe, ['-f','f32le','-ar',str(RATE),'-ac','2','-i','pipe:0',
                     '-af',effect,'-f','f32le','pipe:1'],probe.tobytes())
    samples = np.frombuffer(raw, dtype='<f4')[::2]
    if len(samples) <= marks[-1]+2000:
        raise ValueError('未能校准变调延时，请检查本机音频引擎。')
    pulses = np.abs(samples[marks[:,None]+np.arange(-2000,2001)])
    if not np.isfinite(pulses).all() or np.min(pulses.max(axis=1)) < .005:
        raise ValueError('未能校准变调延时，请检查本机音频引擎。')
    return int(np.median(pulses.argmax(axis=1)-2000))


def _check(path, length=None):
    with sf.SoundFile(path) as track:
        if (track.format not in ('WAV','WAVEX','RF64') or track.channels != 2
                or track.samplerate != RATE or not 0 < len(track) <= 3600*RATE):
            raise ValueError('变调需要不超过一小时的 44.1 kHz 立体声 WAV 分轨。')
        if length is not None and len(track) != length:
            raise ValueError('变调后分轨长度与原音轨不一致，已停止混音。')
        for block in track.blocks(RATE*5, dtype='float32'):
            if not np.isfinite(block).all():
                raise ValueError('变调分轨含有无效采样点。')
        return len(track)


def shift_track(source, dest, semitones, *, vocal=False):
    """Shift both channels together, retaining the original tempo and frame count."""
    if type(semitones) is not int or not -11 <= semitones <= 11:
        raise ValueError('变调幅度必须是 -11 到 11 之间的整数半音。')
    source, dest = Path(source).resolve(), Path(dest).resolve()
    if source == dest or dest.exists():
        raise ValueError('请为变调分轨分配新的文件，已保留原音轨。')
    length = _check(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as folder:
        output = Path(folder)/'shifted.wav'
        if semitones == 0:
            shutil.copyfile(source, output)
        else:
            exe = imageio_ffmpeg.get_ffmpeg_exe()
            ratio = 2. ** (semitones/12.)
            formant = 'preserved' if vocal else 'shifted'
            # Mixed transients keep sustained bass and vocal partials in tune
            # while retaining attacks around drum hits.
            effect = (f'rubberband=pitch={ratio:.12f}:tempo=1:pitchq=quality:'
                      f'transients=mixed:phase=independent:channels=together:formant={formant}')
            first = _PAD + _latency(exe, effect)
            # Warm up before the first syllable and flush past the final beat.
            # Trim by sample number, not rounded timestamps.
            chain = (f'adelay={_PAD}S:all=1,apad=pad_len={_PAD},{effect},'
                     f'atrim=start_sample={first}:end_sample={first+length},asetpts=N/SR/TB')
            _run(exe, ['-protocol_whitelist','file','-f','wav','-i',str(source),
                       '-map','0:a:0','-map_metadata','-1','-af',chain,
                       '-ar',str(RATE),'-ac','2','-c:a','pcm_f32le','-rf64','auto',str(output)])
            _check(output, length)
        output.replace(dest)
    return dest
