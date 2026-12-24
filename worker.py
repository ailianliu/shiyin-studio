"""One independent process per job so cancellation also frees the CUDA context."""
from pathlib import Path
import os
import sys
import time
import traceback

from library import ROOT, JOBS, PROJECTS, VOICES, read, write
import profiles
import duet
import keyfit
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="6")
job = JOBS / sys.argv[1]
work = job / "work"
opts = read(job / "request.json")
mode = opts["mode"]


def progress(fraction, message):
    write(job / "progress.json", dict(percent=round(fraction*100), message=message))


def at(lo, hi):
    return lambda p, msg: progress(lo + (hi-lo)*p, msg)


def run():
    progress(.005, "正在读取本机音频")
    from mixing import duration, normalize, mix
    inputs = sorted(work.glob("input*"))
    if mode not in ('ingest','train','split','cover','mix') or opts.get('engine','rvc')!='rvc':
        raise ValueError('不支持的任务类型，请刷新工作台再试。')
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
        progress(.05, "初始化显卡，首次载入需要一点时间")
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
    reference = dest / 'vocals.wav'
    backing = dest / 'music.wav'
    new_tracks = []
    partner = None
    refine = opts.get('refine', {'preset':'off'})
    refining = refine['preset'] != 'off'
    voice_end = .73 if refining else .89
    if mode == 'cover':
        voice = VOICES / opts["voice"]
        profile = read(voice / 'info.json')
        vocals = work / (take+".wav")
        version = profiles.get_version(profile)
        name = profile['name'] + (f" · V{version['number']}" if version else '')
        performance['voice_version'] = version['id'] if version else ''
        if opts.get('duet') == 'male':
            performance['duet'] = 'male'
            reference, partner = duet.paths(work, take)
            end = start + .46*(voice_end-start)
            duet.separate(dest/'vocals.wav', reference, partner, at(start,end))
            new_tracks.extend((reference,partner))
            start = end
        key_mode = opts.get('key_mode','original')
        shift = 0
        if key_mode != 'original':
            if key_mode == 'auto':
                end = start + .20*(voice_end-start)
                shift = keyfit.recommend(reference,profile,version,at(start,end))
                start = end
            else:
                shift = opts['semitones']
            performance.update(key_mode=key_mode,semitones=shift)
        octaves = keyfit.pitch_octaves(opts['octave'],shift)
        if shift:
            from transpose import shift_track
            # Always shift from the original stems. Keep both originals for
            # listening, later transpositions and the unshifted pitch guide.
            new_music = work/f'music-{take}.wav'
            progress(start, '伴奏同步'+keyfit.describe(shift)+' · 保持原速')
            shift_track(backing,new_music,shift)
            new_tracks.append(new_music)
            backing = new_music
            start += .27*(voice_end-start)
            if partner is not None:
                new_partner = work/f'partner-{take}.wav'
                progress(start, '保留女声音色，同步调整音高')
                shift_track(partner,new_partner,shift,vocal=True)
                new_tracks.append(new_partner)
                partner = new_partner
                start += .24*(voice_end-start)
        progress(start, "正在载入声音模型")
        from voice import convert
        fixed = convert(reference,profiles.model_path(profile),vocals,octaves,opts["blend"],
                        at(start,voice_end),guard=refining and refine.get('repair',True))
        if fixed:
            performance['melody_repairs'] = fixed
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
            performance.update({k:source[k] for k in ('engine','voice_version','duet','key_mode','semitones','melody_repairs') if k in source})
            if source.get('duet') == 'male':
                reference, partner = duet.paths(dest, vocal_id)
                if not (reference.is_file() and partner.is_file()):
                    raise ValueError('找不到原来的对唱分轨，请重新生成只换男声的翻唱。')
            if source.get('semitones'):
                backing = dest/f'music-{vocal_id}.wav'
                if partner is not None:
                    partner = dest/f'partner-{vocal_id}.wav'
                if not backing.is_file() or (partner is not None and not partner.is_file()):
                    raise ValueError('缺少本版变调分轨，请重新生成翻唱。')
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
            raise ValueError('AI 修音只适用于翻唱的歌声。')
        from refinement import render
        origin = dict(name=name, voice=opts['voice'], blend=opts['blend'], octave=opts['octave'], **performance)
        refined = f"refined-{take}.wav"
        mix_input = work/refined
        end = .89 if mode == 'cover' else .72
        report = render(vocals, reference, mix_input, refine, origin, at(start,end))
        start = end
    mix(mix_input, backing,work/filename,progress=at(start,.995),
        partner=partner, focus=refine['level'] if refining else 0,
        beauty_output=work/polished if enhanced else None, **options)
    if mode == 'cover':
        vocals.replace(dest/vocals.name)
        for path in new_tracks:
            path.replace(dest/path.name)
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
