"""Offline, non-destructive note editing for classic 40 kHz RVC dry takes."""
from pathlib import Path
import json
import os
import sys

import numpy as np
import soundfile as sf
from scipy import ndimage
from scipy.signal import resample_poly

from keyfit import pitch_octaves
from vocal_levels import apply_levels
from vocal_identity import TimbreGuard
from vocal_pitch import plan_pitch
from vocal_repair import LocalRepair, original_model
from vocal_shift import shift_notes
from vocal_tone import apply_tone

RATE = 40000
HOP = 400


def _read(track, start, end):
    hop = track.samplerate//100
    track.seek(min(start*hop, len(track)))
    x = track.read((end-start)*hop, dtype='float32', always_2d=True,
                   fill_value=0.).mean(axis=1)
    if not np.isfinite(x).all():
        raise ValueError('修音人声音轨含有无效采样点。')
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


def _singing_center(origin):
    """Use recordings from the take's training version, even after a model switch."""
    from library import read
    fallback = 180.
    try:
        model = original_model(origin)
        if model is None or model.parent.parent.name != 'versions':
            return fallback
        bank = read(model.parents[2]/'info.json')
        version = next(v for v in bank['versions'] if v['id']==model.parent.name)
        ids = set(version['sample_ids'])
        hist = np.zeros(128)
        for s in bank['samples']:
            if s['id'] in ids and s.get('guide_step') in ('melody','variety'):
                counts = np.asarray(s.get('pitches', []), dtype=float)
                if counts.shape == hist.shape and np.isfinite(counts).all() and (counts>=0).all():
                    hist += counts
        if hist.sum() < 6:
            return fallback
        midi = np.searchsorted(hist.cumsum(),hist.sum()*.5)
        return float(np.clip(440.*2**((midi-69)/12.), 115., 310.))
    except (OSError, KeyError, StopIteration, ValueError, TypeError):
        return fallback


def _process(track, ref, output, settings, origin, progress, offset, predictor):
    shift = pitch_octaves(origin.get('octave',0),origin.get('semitones',0))
    f0, guide = _analyse(track,ref,offset,shift,predictor,progress)
    progress(.48,'辨认连唱、滑音、颤音和异常跳音')
    target, repairs = plan_pitch(f0,guide,**{k:settings[k] for k in ('tune','stability','vibrato','repair')})
    blocked = ndimage.maximum_filter1d(repairs,7,mode='constant')
    retry = LocalRepair(origin,predictor)
    guard = TimbreGuard(origin)
    tuned = accepted = skipped = harsh = mud = 0
    range_tone = settings.get('range_tone',0)
    center = _singing_center(origin) if range_tone else 180.
    low = high = 0
    breath, level_peak = 0., 0.
    with sf.SoundFile(output,'w',RATE,1,subtype='PCM_24') as writer:
        for a,b in _sections(f0,blocked):
            left,right = max(0,a-260), min(len(f0),b+260)
            ctx = slice(left,right)
            core = slice(a-left,b-left)
            central = slice((a-left)*HOP,(b-left)*HOP)
            data = _read(track,left,right)
            dry = data[central].copy()
            actual = f0[ctx].copy()
            patches = []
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
                    if done:
                        actual[core][lo:hi] = target[a+lo:a+hi]
                        patches.append((lo,hi))
                    else:
                        skipped += 1
            clean, edited = shift_notes(data[central],RATE,f0[a:b],target[a:b],blocked[a:b])
            data[central] = clean
            actual[core][edited] = target[a:b][edited]
            masks = {}
            data,_ = apply_tone(data,RATE,actual,settings.get('tone',0),core,masks=masks,
                                range_tone=range_tone, center_hz=center)
            progress(.5+.48*a/len(f0),'复核修音前后的音色，保留原来的唱腔')
            rejected = guard.check(dry,data[central],RATE,f0[a:b])
            for lo,hi in patches:
                if rejected[lo:hi].any():
                    skipped += 1
                else:
                    accepted += 1
            tuned += int(np.count_nonzero(edited & ~rejected))
            harsh += int(np.count_nonzero(masks['harsh'][core] & ~rejected))
            mud += int(np.count_nonzero(masks['mud'][core] & ~rejected))
            if range_tone:
                low += int(np.count_nonzero(masks['low'][core] & ~rejected))
                high += int(np.count_nonzero(masks['high'][core] & ~rejected))
            audio, stats = apply_levels(data,RATE,f0[ctx],settings['level'],settings['breath'],core)
            level_peak = max(level_peak,stats['level_peak_db'])
            breath += stats['breath_seconds']
            chunk = _peak_guard(audio)[central][:len(track)-a*HOP]
            if not np.isfinite(chunk).all() or np.max(np.abs(chunk)) > 1:
                raise ValueError('修音结果出现异常峰值，已保留原始歌声。')
            writer.write(chunk)
            progress(.5+.48*b/len(f0),f'调整音准、力度和呼吸 · {b//100} / {len(f0)//100} 秒')
        if writer.tell()!=len(track):
            raise ValueError('修音长度不匹配，已停止混音。')
    progress(1.,'AI 修音完成')
    report = dict(tuned_seconds=tuned/100, repaired_count=accepted, rerendered_count=accepted,
                harsh_seconds=harsh/100, mud_seconds=mud/100, protected_seconds=guard.protected/100,
                checked_seconds=guard.checked/100, reference_checked=guard.reference is not None and guard.checked>0,
                skipped_count=skipped, breath_seconds=round(breath,2), level_peak_db=level_peak)
    if range_tone:
        report.update(high_seconds=high/100, low_seconds=low/100)
    return report


def render(source, reference, output, settings, origin, progress=lambda *_:None, offset=0):
    if Path(output).exists() or Path(output).resolve() in (Path(source).resolve(),Path(reference).resolve()):
        raise ValueError('请为修音分配独立的新音轨。')
    if origin.get('engine','rvc')!='rvc' or origin.get('take')=='vocals' or settings['preset']=='off':
        raise ValueError('请选用翻唱的干声并开启AI 修音。')
    with sf.SoundFile(source) as track, sf.SoundFile(reference) as ref:
        if (track.samplerate!=RATE or track.channels!=1 or not 0<len(track)<=RATE*3600
                or ref.samplerate!=44100 or ref.channels not in (1,2) or not len(ref)):
            raise ValueError('修音需要翻唱的原始干声及对应的原唱分轨。')
        progress(.01,'载入本机音高分析模型')
        from voice import RMVPE0Predictor, MODELS, DEVICE
        predictor = RMVPE0Predictor(MODELS/'rmvpe.pt',DEVICE)
        return _process(track,ref,output,settings,origin,progress,offset,predictor)


if __name__ == '__main__':
    # Auditions run in a short-lived process so GPU memory is returned even
    # when the browser stops listening. No filenames from the HTTP caller.
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='6')
    render(**json.load(sys.stdin))
