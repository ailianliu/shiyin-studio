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
from mixing import polish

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


def _preview_refine(path, source, data, first, settings, origin):
    """Process only the preview window, aligned with its original vocal."""
    if data.shape[1]!=1:
        raise ValueError('请选择经典翻唱的单声道干声。')
    sf.write(path/'dry.wav',data,40000,subtype='FLOAT')
    args = dict(source=str(path/'dry.wav'),reference=str(Path(source).parent/'vocals.wav'),
                output=str(path/'refined.wav'),settings=settings,origin=origin,offset=first//400)
    try:
        subprocess.run([sys.executable,'-X','utf8',str(Path(__file__).with_name('refinement.py'))],
                       input=json.dumps(args).encode(),timeout=150,check=True,
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    except subprocess.TimeoutExpired as exc:
        raise ValueError('精修试听超时，请检查显卡占用后重试。') from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError('精修试听未能完成，请检查原唱分轨、歌声文件和显卡占用。') from exc
    wet,rate = sf.read(path/'refined.wav',dtype='float32',always_2d=True)
    if rate!=40000 or wet.shape!=data.shape or not np.isfinite(wet).all():
        raise ValueError('精修试听长度或格式异常。')
    return wet


def _stereo(data, rate):
    if rate != RATE:
        factor = gcd(rate,RATE)
        data = resample_poly(data,RATE//factor,rate//factor,axis=0)
    return np.repeat(data,2,axis=1) if data.shape[1]==1 else data


def render_pair(source, position, beauty, amount, *, refine=None, origin=None):
    with sf.SoundFile(source) as track:
        rate = track.samplerate
        if rate not in (40000,44100) or track.channels not in (1,2) or not len(track):
            raise ValueError('试听需要已分离或已转换的人声音轨。')
        start = _start(track, position)
        # Include context for the filters, compressor and sibilance detector.
        first = max(0, start-2*rate)
        if refine:
            if rate!=40000:
                raise ValueError('精修试听需要经典翻唱的人声。')
            first -= first % 400
        track.seek(first)
        data = track.read(start-first+(SECONDS+2)*rate, dtype='float32', always_2d=True)
    if not np.isfinite(data).all():
        raise ValueError('音频含有无效采样点。')
    offset = round((start-first)*RATE/rate)
    section = slice(offset,offset+SECONDS*RATE)
    original = _stereo(data,rate)
    raw = original[section].copy()
    if not len(raw) or np.max(np.abs(raw)) < .0002:
        raise ValueError('这段没有明显人声，请将播放进度拖到有人唱歌的位置。')
    with TemporaryDirectory(prefix='singing-audition-') as tmp:
        path = Path(tmp)
        if refine:
            original = _stereo(_preview_refine(path,source,data,first,refine,origin),rate)
        if refine and (beauty=='off' or not amount):
            processed = original[section].copy()
        else:
            raw = original[section].copy()
            sf.write(path/'before.wav',original,RATE,subtype='FLOAT')
            polish(path/'before.wav',path/'after.wav',beauty=beauty,beauty_amount=amount)
            with sf.SoundFile(path/'after.wav') as wet:
                wet.seek(offset)
                processed = wet.read(len(raw),dtype='float32',always_2d=True)
    if processed.shape!=raw.shape or not np.isfinite(processed).all():
        raise ValueError('美化试听长度或音频格式异常。')
    # Same fade and safety gain for both so a louder button does not win.
    gain = .94 / max(1.,float(np.max(np.abs(raw))),float(np.max(np.abs(processed))))
    n = min(440,len(raw)//2)
    for samples in (raw,processed):
        samples *= gain
        if n:
            fade = np.linspace(0,1,n,dtype='float32')[:,None]
            samples[:n] *= fade
            samples[-n:] *= fade[::-1]
    return _wav(raw), _wav(processed), round(start/rate,3)


def saved_pair(dry, final, position):
    """A/B the actual saved vocal, including all processing, level-matched without re-inference."""
    from mixing import _gain
    with sf.SoundFile(dry) as source, sf.SoundFile(final) as after:
        if source.samplerate != 40000 or source.channels != 1 or after.samplerate not in (40000,RATE):
            raise ValueError('音轨格式异常。')
        start = _start(source,position) / source.samplerate
        def clip(stream):
            hz=stream.samplerate
            first=max(0, int(start*100)-10)
            stream.seek(min(len(stream),first*(hz//100)))
            offset=round((start-first/100)*RATE)
            data=stream.read((SECONDS+1)*hz,dtype='float32',always_2d=True)
            return _stereo(data,hz)[offset:offset+SECONDS*RATE].copy()
        a,b=clip(source),clip(after)
    n=min(len(a),len(b))
    a,b=a[:n],b[:n]
    if n<128 or any(not np.isfinite(v).all() or np.max(np.abs(v))<.0002 for v in (a,b)):
        raise ValueError('这段没有明显人声，请移到有人唱歌的位置。')
    # Match K-weighted, gated loudness for audition only. Preserve the export.
    ga,gb=(_gain([v],-48,0) for v in (a,b))
    norm=max(ga,gb)
    a*=ga/norm
    b*=gb/norm
    gain=.94/max(1.,float(abs(a).max()),float(abs(b).max()))
    fade=np.linspace(0,1,min(n//2,440),dtype='float32')[:,None]
    for x in (a,b):
        x*=gain
        x[:len(fade)]*=fade
        x[-len(fade):]*=fade[::-1]
    return _wav(a),_wav(b),round(start,3)
