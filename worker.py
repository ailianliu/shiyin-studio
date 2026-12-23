"""One independent process per job so cancellation also releases accelerator memory."""
from pathlib import Path
import os
import shutil
import sys
import time
import traceback

from library import ROOT, JOBS, PROJECTS, VOICES, read, write, uid
import profiles
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="6")
job = JOBS / sys.argv[1]
work = job / "work"
opts = read(job / "request.json")
mode = opts["mode"]


def progress(fraction, message):
    write(job / "progress.json", dict(percent=round(fraction*100), message=message))


def at(lo, hi):
    return lambda p, msg: progress(lo + (hi-lo)*p, msg)


def preview_song(folder, profile, offset=0, first=.02):
    """Render a short, temporary audition without changing a project's manifest."""
    import soundfile as sf
    from audition import _start, SECONDS
    from mixing import mix
    import soul_engine
    progress(first, "定位试听片段")
    with sf.SoundFile(folder/'vocals.wav') as track, sf.SoundFile(folder/'music.wav') as backing:
        if track.samplerate!=44100 or backing.samplerate!=44100:
            raise ValueError("请重新导入工作台的两条分轨。")
        span = min(len(track), len(backing), SECONDS*44100)
        start = min(_start(track, max(0,opts['position']-offset)), len(backing)-span)
        track.seek(start)
        backing.seek(start)
        for name,stream in [('vocals',track),('music',backing)]:
            sf.write(work/(name+'.wav'),stream.read(span,dtype='float32'),44100,subtype='FLOAT')
    stage = work/'preview'
    stage.mkdir()
    meta = soul_engine.convert(work/'vocals.wav',stage/'vocal.wav',profile,opts,at(first+.02,.9))
    mix(stage/'vocal.wav',work/'music.wav',stage/'mix.wav',progress=at(.91,.995),
        **{k:opts[k] for k in ('vocal_db','music_db','delay_ms','reverb','beauty','beauty_amount')})
    stage.replace(job/'preview')
    return dict(preview=True, start=round(offset+start/44100,3), seconds=round(span/44100,3),
                reference_name=meta['name'],reference=meta['id'])


def preview_input(inputs):
    """Use existing stems when possible. Never publish the temporary separation."""
    import soundfile as sf
    from mixing import normalize
    profile=read(VOICES/opts['voice']/'info.json')
    if opts['project']:
        return preview_song(PROJECTS/opts['project'],profile)
    if opts['source']=='demo':
        return preview_song(ROOT/'demo',profile)
    from separation import separate
    progress(.01,'准备试听片段')
    song=normalize(inputs[0],work/'input-song.wav')
    folder=work/'stems'
    folder.mkdir()
    with sf.SoundFile(song) as stream:
        if len(stream)<44100:
            raise ValueError('试听需要至少一秒的音频。')
        # At the beginning, allow time to find a vocal after a long intro.
        # Elsewhere only separate the requested span and a little context.
        pos=max(0,min(round(opts['position']*44100),len(stream)-12*44100))
        offset=max(0,pos-2*44100)
        stream.seek(offset)
        snippet=stream.read((60 if pos<4410 else 16)*44100,dtype='float32')
        sf.write(folder/'song.wav',snippet,44100,subtype='FLOAT')
    separate(folder/'song.wav',folder/'vocals.wav',folder/'music.wav',at(.03,.37))
    return preview_song(folder,profile,offset/44100,.38)


def run():
    progress(.005, "正在读取本机音频")
    from mixing import duration, normalize, mix
    inputs = sorted(work.glob("input*"))
    if mode == 'soul_preview':
        return preview_input(inputs)
    if mode in ("ingest", "train") and not opts.get("synthetic"):
        return profiles.process(opts, inputs, work, job.name, progress)
    if mode == "train":  # Standalone legacy demo builder
        dest = VOICES / job.name
        sources = []
        seconds = 0
        for i, path in enumerate(inputs):
            progress(.01+.04*i/len(inputs), f"整理录音 · {i+1} / {len(inputs)}")
            wav = normalize(path, work / f"sample{i}.wav", 40000, 1)
            seconds += duration(wav)
            if seconds > 3600:
                raise ValueError("录音总长超过 60 分钟。请精简后再训练。")
            sources.append(wav)
        if seconds < 15:
            raise ValueError("请至少提供 15 秒清晰录音。正式训练建议使用 10 至 20 分钟干净的独唱。")
        progress(.05, "准备训练，首次载入需要一点时间")
        from voice import train
        details = train(sources, work / "voice.safetensors", opts['epochs'], at(.05,.99))
        dest.mkdir(exist_ok=True)
        (work / "voice.safetensors").replace(dest / "voice.safetensors")
        info = dict(id=job.name, name=opts["name"], duration=round(seconds,2),
                    updated=time.time(), demo=opts.get('synthetic',False), **details)
        write(dest / "info.json", info)
        return {"voice":job.name}

    if opts.get("project"):
        pid = opts['project']
        dest = PROJECTS / pid
        info = read(dest / 'info.json')
        start = 0.
    else:
        pid = job.name
        dest = PROJECTS / pid
        staging = work / 'stems'
        staging.mkdir(exist_ok=True)
        imported = opts["source"] == "tracks"
        start = 1 if mode == 'split' else (.53 if mode == 'cover' else .80)
        if imported:
            normalize(inputs[0], staging/'vocals.wav')
            normalize(inputs[1], staging/'music.wav')
            start = .08
        else:
            source = ROOT/"demo/song.wav" if opts["source"] == "demo" else inputs[0]
            normalize(source, staging / "song.wav")
            if duration(staging/"song.wav") < 1:
                raise ValueError("歌曲不足 1 秒，请换一首完整的歌曲。")
            progress(.03, "正在载入分离模型，首次启动需要一点时间")
            from separation import separate
            separate(staging/'song.wav', staging/'vocals.wav', staging/'music.wav', at(.03,start))
        seconds = duration(staging/'music.wav')
        info = dict(id=pid,name=opts["title"],duration=round(seconds,2),updated=time.time(),
                    imported=imported,versions=[])
        write(staging / "info.json",info)
        staging.replace(dest)
    if mode == 'split':
        return {"project":pid}
    take = job.name
    performance = dict(engine='rvc')
    refine = opts.get('refine', {'preset':'off'})
    refining = refine['preset'] != 'off'
    voice_end = .73 if refining else .89
    if mode == 'cover':
        voice = VOICES / opts["voice"]
        profile = read(voice / 'info.json')
        vocals = work / (take+".wav")
        if opts.get('engine')=='soulx':
            import soul_engine
            meta=soul_engine.convert(dest/'vocals.wav',vocals,profile,opts,at(start,.89))
            name=profile['name']+' · SoulX'
            performance=dict(engine='soulx',reference=meta['id'],reference_name=meta['name'],
                             reference_start=meta['start'],reference_seconds=meta['seconds'],
                             performance=opts['performance'],performance_amount=opts['performance_amount'])
        else:
            version = profiles.get_version(profile)
            name = profile['name'] + (f" · V{version['number']}" if version else '')
            performance['voice_version'] = version['id'] if version else ''
            progress(start+.01, "正在载入声音模型")
            from voice import convert
            convert(dest/"vocals.wav",profiles.model_path(profile),vocals,opts["octave"],opts["blend"],at(start,voice_end))
        start = voice_end
        vocal_id = take
    else:
        vocal_id = opts.get('take') or 'vocals'
        vocals = dest / (vocal_id+'.wav')
        # All mix versions read the immutable dry take. Do not accidentally
        # attribute it to the voice or pitch currently selected for a new cover.
        source = next((v for v in reversed(info['versions']) if v['take']==vocal_id), None)
        name = "原人声" if vocal_id == 'vocals' else source["name"]
        if vocal_id == 'vocals':
            opts.update(voice='', octave=0, blend=.45)
        elif source:
            opts.update({key:source[key] for key in ('voice','octave','blend')})
            performance.update({k:source[k] for k in ('engine','voice_version','reference','reference_name',
                'reference_start','reference_seconds','performance','performance_amount') if k in source})
    fmt = opts['format']
    filename = f"mix-{take}.{fmt}"
    options = {key:opts[key] for key in ('vocal_db','music_db','delay_ms','reverb')}
    options.update(beauty=opts.get('beauty','off'),beauty_amount=opts.get('beauty_amount',45))
    enhanced = options['beauty']!='off' and options['beauty_amount']>0
    polished = f"polished-{take}.wav" if enhanced else None
    refined, report = None, None
    mix_input = vocals
    if refining:
        if vocal_id == 'vocals' or performance['engine'] != 'rvc':
            raise ValueError('录音室精修只适用于经典翻唱的歌声。')
        from refinement import render
        origin = dict(name=name, voice=opts['voice'], blend=opts['blend'], octave=opts['octave'], **performance)
        refined = f"refined-{take}.wav"
        mix_input = work/refined
        end = .89 if mode == 'cover' else .72
        report = render(vocals, dest/'vocals.wav', mix_input, refine, origin, at(start,end))
        start = end
    mix(mix_input, dest/"music.wav",work/filename,progress=at(start,.995),
        beauty_output=work/polished if enhanced else None, **options)
    if mode == 'cover':
        vocals.replace(dest/vocals.name)
    if refined:
        mix_input.replace(dest/refined)
    if enhanced:
        (work/polished).replace(dest/polished)
    (work/filename).replace(dest/filename)
    info['updated'] = time.time()
    info['versions'].insert(0, dict(id=take, take=vocal_id, name=name, file=filename, time=time.time(),
                                    mode=mode, format=fmt, voice=opts.get('voice',''), octave=opts['octave'],
                                    blend=opts['blend'], refined=refined, refine=refine, refine_report=report,
                                    polished=polished, **performance, **options))
    write(dest / 'info.json', info)
    return {"project":pid, "version":take}


try:
    result = run()
    write(job/"result.json",dict(ok=True, **result))
except Exception as exc:
    traceback.print_exc()
    if isinstance(exc, ValueError):
        message = str(exc)[:220]
    elif "out of memory" in str(exc).lower() or isinstance(exc, MemoryError):
        message = "显存或内存不足。请关闭占用显卡的其他软件，再重试。"
    elif isinstance(exc, FileNotFoundError):
        message = "找不到所需音频或模型，请检查文件是否被移动。"
    else:
        message = "处理遇到问题，请检查音频后重试。错误详情已写入任务日志。"
    write(job/"result.json",dict(ok=False,message=message))
    sys.exit(1)
