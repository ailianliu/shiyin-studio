"""Offline, non-destructive note editing for classic 40 kHz RVC dry takes."""
from pathlib import Path
import json
import os
import sys

import numpy as np
import soundfile as sf
from scipy import ndimage
from scipy.signal import resample_poly

from vocal_levels import apply_levels
from vocal_pitch import plan_pitch
from vocal_repair import LocalRepair
from vocal_shift import shift_notes

RATE = 40000
HOP = 400


def _read(track, start, end):
    hop = track.samplerate//100
    track.seek(min(start*hop, len(track)))
    x = track.read((end-start)*hop, dtype='float32', always_2d=True,
                   fill_value=0.).mean(axis=1)
    if not np.isfinite(x).all():
        raise ValueError('精修人声音轨含有无效采样点。')
    return x


def _to16(x, rate):
    return resample_poly(x,16000,rate).astype('float32',copy=False)


def _contour(predictor, clip, frames):
    peak = np.max(np.abs(clip))
    if peak < .0002:
        return np.zeros(frames,dtype='float32')
    # Padding keeps spectral analysis valid on very short final blocks.
    if len(clip)<16000:
        clip = np.pad(clip,(0,16000-len(clip)))
    vals = predictor.infer_from_audio(clip*min(5.,.9/peak))
    f0 = np.asarray(vals[:frames],dtype='float32').copy()
    energy = np.mean(clip[:frames*160].reshape(frames,160)**2,axis=1)
    f0[(energy<1.e-8) | ~np.isfinite(f0) | (f0<50) | (f0>1100)] = 0
    return f0


def _analyse(track, ref, offset, octave, predictor, progress):
    # Keep only the two pitch tracks for the full song. This lets a short
    # edit use the song's tuning without loading an hour of stereo into RAM.
    size = (len(track)+HOP-1)//HOP
    f0, guide = np.zeros((2,size),dtype='float32')
    for a in range(0,size,2000):
        b = min(a+2000,size)
        left,right = max(0,a-100),min(size,b+100)
        for stream, dest, pos in ((track,f0,0),(ref,guide,offset)):
            x = _to16(_read(stream,left+pos,right+pos),stream.samplerate)
            dest[a:b] = _contour(predictor,x,right-left)[a-left:b-left]
        progress(.04+.43*b/size, f'比对原唱和新歌声的音高 · {b//100} / {size//100} 秒')
    return f0, guide * (2.**octave)


def _sections(f0, blocked):
    # Prefer rests for block boundaries, avoid crossing candidate repairs.
    edge = 0
    activity = ndimage.uniform_filter1d((f0>0).astype(float),41)
    activity += 2*ndimage.maximum_filter1d(blocked,61)
    while len(f0)-edge>4200:
        stop = edge+3000+int(np.argmin(activity[edge+3000:edge+4000]))
        yield edge, stop
        edge = stop
    yield edge, len(f0)


def _peak_guard(x):
    # Attenuate only at occasional new peaks, never normalize a whole song.
    if np.max(np.abs(x)) > .985:
        peak = ndimage.maximum_filter1d(np.abs(x), 1601)
        gain = np.minimum(1.,.985/np.maximum(peak,.001))
        x *= ndimage.uniform_filter1d(gain, 1201)
    return x


def _process(track, ref, output, settings, origin, progress, offset, predictor):
    f0, guide = _analyse(track,ref,offset,origin.get('octave',0),predictor,progress)
    progress(.48,'识别长音、滑音和短暂的异常跳音')
    target, repairs = plan_pitch(f0,guide,**{k:settings[k] for k in ('tune','stability','vibrato','repair')})
    blocked = ndimage.maximum_filter1d(repairs,7,mode='constant')
    retry = LocalRepair(origin,predictor)
    tuned = accepted = skipped = 0
    breath, level_peak = 0., 0.
    with sf.SoundFile(output,'w',RATE,1,subtype='PCM_24') as writer:
        for a,b in _sections(f0,blocked):
            left,right = max(0,a-260), min(len(f0),b+260)
            ctx = slice(left,right)
            core = slice(a-left,b-left)
            central = slice((a-left)*HOP,(b-left)*HOP)
            data = _read(track,left,right)
            # Never splice across a block join. Regions outside the core
            # contribute context only to the gain detector.
            intervals = np.flatnonzero(np.diff(np.r_[False,repairs[a:b],False])).reshape(-1,2)
            if len(intervals):
                progress(.5+.48*a/len(f0),'核对可疑跳音，尝试用原版音色局部换声')
                source16 = _to16(_read(ref,left+offset,right+offset),ref.samplerate)
                for lo,hi in intervals:
                    done = False
                    if lo>=3 and hi<=b-a-3:
                        try:
                            done = retry.attempt(data,source16,f0[ctx],target[ctx],lo+a-left,hi+a-left)
                        except (ValueError, OSError, RuntimeError) as exc:
                            if 'out of memory' in str(exc).lower():
                                raise
                            print('跳过无法验证的局部换声',type(exc).__name__,file=sys.stderr)
                    accepted += int(done)
                    skipped += int(not done)
            clean, edited = shift_notes(data[central],RATE,f0[a:b],target[a:b],blocked[a:b])
            data[central] = clean
            tuned += int(np.count_nonzero(edited))
            audio, stats = apply_levels(data,RATE,f0[ctx],settings['level'],settings['breath'],core)
            level_peak = max(level_peak,stats['level_peak_db'])
            breath += stats['breath_seconds']
            chunk = _peak_guard(audio)[central][:len(track)-a*HOP]
            if not np.isfinite(chunk).all() or np.max(np.abs(chunk)) > 1:
                raise ValueError('精修结果出现异常峰值，已保留原始歌声。')
            writer.write(chunk)
            progress(.5+.48*b/len(f0),f'精修音准、力度和呼吸 · {b//100} / {len(f0)//100} 秒')
        if writer.tell()!=len(track):
            raise ValueError('精修长度不匹配，已停止混音。')
    progress(1.,'录音室精修完成')
    return dict(tuned_seconds=tuned/100, repaired_count=accepted, rerendered_count=accepted,
                skipped_count=skipped, breath_seconds=round(breath,2), level_peak_db=level_peak)


def render(source, reference, output, settings, origin, progress=lambda *_:None, offset=0):
    if Path(output).exists() or Path(output).resolve() in (Path(source).resolve(),Path(reference).resolve()):
        raise ValueError('请为精修分配独立的新音轨。')
    if origin.get('engine','rvc')!='rvc' or origin.get('take')=='vocals' or settings['preset']=='off':
        raise ValueError('请选用经典翻唱的干声并开启录音室精修。')
    with sf.SoundFile(source) as track, sf.SoundFile(reference) as ref:
        if (track.samplerate!=RATE or track.channels!=1 or not 0<len(track)<=RATE*3600
                or ref.samplerate!=44100 or ref.channels not in (1,2) or not len(ref)):
            raise ValueError('精修需要经典翻唱的原始干声及对应的原唱分轨。')
        progress(.01,'载入本机音高分析模型')
        from voice import RMVPE0Predictor, MODELS, DEVICE
        predictor = RMVPE0Predictor(MODELS/'rmvpe.pt',DEVICE)
        return _process(track,ref,output,settings,origin,progress,offset,predictor)


if __name__ == '__main__':
    # Auditions run in a short-lived process so GPU memory is returned even
    # when the browser stops listening. No filenames from the HTTP caller.
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='6')
    render(**json.load(sys.stdin))
