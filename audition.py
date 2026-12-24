"""Short paired vocal auditions. Only read the chosen raw WAV, never write to a project."""
from io import BytesIO
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from math import gcd

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
from mixing import _gain, mix, polish

RATE = 44100
SECONDS = 12


def _start(track, position):
    rate = track.samplerate
    last = max(0, len(track) - SECONDS*rate)
    if position >= .1 or last == 0:
        return min(round(position*rate), last)
    # Skip quiet instrumental intros. Require two active 100ms frames in
    # quick succession so a click or a short separation artifact is ignored.
    step = rate//10
    energies = []
    for data in track.blocks(10 * step, dtype='float32', always_2d=True):
        n = len(data)//step
        if n:
            block = data[:n*step].reshape(n, -1)
            energies.extend(np.mean(block**2,axis=1))
        if len(energies) >= 900:
            break
    energies = np.asarray(energies)
    active = energies > max(1e-8, np.percentile(energies,98)*.018)
    starts = np.flatnonzero(active[:-1] & active[1:])
    return min(last, max(0, int(starts[0])-3)*step) if len(starts) else 0


def _wav(data):
    result = BytesIO()
    sf.write(result,data,RATE,format='WAV',subtype='PCM_24')
    return result.getvalue()


def _preview_refine(path, reference, data, first, settings, origin):
    """Process only the preview window, aligned with its original vocal."""
    if data.shape[1]!=1:
        raise ValueError('请选择翻唱的单声道干声。')
    sf.write(path/'dry.wav',data,40000,subtype='FLOAT')
    args = dict(source=str(path/'dry.wav'),reference=str(reference),
                output=str(path/'refined.wav'),settings=settings,origin=origin,offset=first//400)
    try:
        subprocess.run([sys.executable,'-X','utf8',str(Path(__file__).with_name('refinement.py'))],
                       input=json.dumps(args).encode(),timeout=150,check=True,
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    except subprocess.TimeoutExpired as exc:
        raise ValueError('修音试听超时，请检查显卡占用后重试。') from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError('修音试听未能完成，请检查原唱分轨、歌声文件和显卡占用。') from exc
    wet,rate = sf.read(path/'refined.wav',dtype='float32',always_2d=True)
    if rate!=40000 or wet.shape!=data.shape or not np.isfinite(wet).all():
        raise ValueError('修音试听长度或格式异常。')
    return wet


def _stereo(data, rate):
    if rate != RATE:
        factor = gcd(rate,RATE)
        data = resample_poly(data,RATE//factor,rate//factor,axis=0)
    return np.repeat(data,2,axis=1) if data.shape[1]==1 else data


def _clip(source, target, at, frames):
    with sf.SoundFile(source) as track:
        if track.samplerate!=RATE or track.channels not in (1,2):
            raise ValueError('伴奏和保留的女声应为作品中的 44.1 kHz 音轨。')
        track.seek(min(at,len(track)))
        audio = track.read(frames,dtype='float32',always_2d=True,fill_value=0.)
    sf.write(target,audio,RATE,subtype='FLOAT')
    return target


def _with_backing(path, backing, at, original, refined, section, beauty, amount, level, options, partner):
    music = _clip(backing,path/'music.wav',at,len(original))
    if partner is not None:
        partner = _clip(partner,path/'partner.wav',at,len(original))
    pair = []
    for take, focus in ((original,0),(refined,level)):
        sf.write(path/'solo.wav',take,RATE,subtype='FLOAT')
        mix(path/'solo.wav',music,path/'mix.wav',focus=focus,partner=partner,
            beauty=beauty,beauty_amount=amount,**options)
        pair.append(sf.read(path/'mix.wav',start=section.start,stop=section.stop,
                            dtype='float32',always_2d=True)[0])
    return pair


def render_pair(source, position, beauty, amount, *, refine=None, origin=None,
                compare='auto', mix_options=None, both=False, partner=None, reference=None, backing=None):
    if both and (not refine or compare not in ('mix','vocal')):
        raise ValueError('请先选择修音对比。')
    if refine and partner is not None and reference is None:
        raise ValueError('缺少男声分轨，无法进行修音试听。')
    if reference is None:
        reference = Path(source).parent/'vocals.wav'
    with sf.SoundFile(source) as track:
        rate = track.samplerate
        if rate not in (40000,44100) or track.channels not in (1,2) or not len(track):
            raise ValueError('试听需要已分离或已转换的人声音轨。')
        start = _start(track, position)
        # Include context for the filters, compressor and sibilance detector.
        first = max(0, start-3*rate)
        if refine:
            if rate!=40000:
                raise ValueError('修音试听需要翻唱的人声。')
            first -= first % 400
        track.seek(first)
        data = track.read(start-first+(SECONDS+3)*rate, dtype='float32', always_2d=True)
    if not np.isfinite(data).all():
        raise ValueError('音频含有无效采样点。')
    offset = round((start-first)*RATE/rate)
    section = slice(offset,offset+SECONDS*RATE)
    original = _stereo(data,rate)
    raw = original[section].copy()
    if not len(raw) or np.max(np.abs(raw)) < .0002:
        if partner is not None:
            raise ValueError('这段没有明显男声，请将播放进度拖到有男声的位置。')
        raise ValueError('这段没有明显人声，请将播放进度拖到有人唱歌的位置。')
    with TemporaryDirectory(prefix='singing-audition-') as tmp:
        path = Path(tmp)
        vocal = _stereo(_preview_refine(path,reference,data,first,refine,origin),rate) if refine else original
        if compare=='mix' or both:
            backing = backing or Path(source).parent/'music.wav'
            mixes = _with_backing(path,backing,round(first*RATE/rate),original,vocal,
                                  section,beauty,amount,refine['level'],mix_options or {},partner)
            if both:
                pairs = {'mix': _finish(*mixes,True),
                         'vocal': _finish(raw,vocal[section].copy(),True)}
                other = 'vocal' if compare=='mix' else 'mix'
                return *pairs[compare],round(start/rate,3),*pairs[other]
            raw,processed = mixes
        elif compare=='vocal' or (refine and (beauty=='off' or not amount)):
            processed = vocal[section].copy()
        else:
            raw = vocal[section].copy()
            sf.write(path/'before.wav',vocal,RATE,subtype='FLOAT')
            polish(path/'before.wav',path/'after.wav',beauty=beauty,beauty_amount=amount)
            with sf.SoundFile(path/'after.wav') as wet:
                wet.seek(offset)
                processed = wet.read(len(raw),dtype='float32',always_2d=True)
    return *_finish(raw,processed,compare in ('mix','vocal')),round(start/rate,3)


def _finish(raw, processed, match):
    if processed.shape!=raw.shape or not np.isfinite(processed).all() or not np.isfinite(raw).all():
        raise ValueError('试听长度或音频格式异常。')
    if match:
        processed *= np.clip(_gain([processed],-48,0)/_gain([raw],-48,0),.5,2.)
    # Apply the same safety gain and fade after loudness matching.
    gain = .94 / max(1.,float(np.max(np.abs(raw))),float(np.max(np.abs(processed))))
    n = min(440,len(raw)//2)
    for samples in (raw,processed):
        samples *= gain
        if n:
            fade = np.linspace(0,1,n,dtype='float32')[:,None]
            samples[:n] *= fade
            samples[-n:] *= fade[::-1]
    return _wav(raw), _wav(processed)
