"""Durable personal recordings and immutable, branchable training versions.

Only the final atomic manifest makes a recording or trained version visible.
Original uploaded files are left untouched. Saved copies are mono 40 kHz WAV.
"""
from pathlib import Path
from typing import Literal, get_args
import hashlib
import logging
import re
import shutil
import time

from library import ROOT, VOICES, read, write, uid
import personal

RATE = 40000
MANIFEST = 2
MAX_AUDIO = 3600 * RATE
GuideStep = Literal['speech', 'melody', 'variety', 'free']
GUIDE_STEPS = get_args(GuideStep)
SINGING = ('melody', 'variety')
GUIDE_TASK_PATTERN = (r'^(?:focus1-([0-9a-f]{32})-'
                      r'(?:friends|deskmate|kiss|heroes|childhood|ocean|sailor|moon|soft|vowels))?$')


def new_profile(name):
    return dict(id=uid(), schema=MANIFEST, name=name, updated=time.time(), demo=False,
                current='', samples=[], versions=[], last_import={}, duration=0, epochs=0)


def get_version(info, key=None):
    key = info.get('current') if key is None else key
    return next((v for v in info.get('versions', []) if v['id'] == key), None)


def model_path(info):
    root = VOICES/info['id']
    version = get_version(info)
    if version:
        return root/'versions'/version['id']/'voice.safetensors'
    return root/'voice.safetensors'


def summary(info):
    if info.get('schema') != MANIFEST:
        return info
    current = get_version(info)
    return dict(id=info['id'], name=info['name'], updated=info['updated'], demo=False,
                schema=MANIFEST, current=info['current'], duration=info['duration'],
                personal=personal.load(VOICES/info['id']/'versions'/current['id']) if current else None,
                epochs=info['epochs'], count=len(info['samples']),
                version_count=len(info['versions']), number=current['number'] if current else 0)


def view(info):
    # Keep embeddings, per-frame statistics, fingerprints and checkpoint paths private.
    samples = [{k: v for k, v in s.items() if k not in ('pitches','digest')} for s in info['samples']]
    versions = [{k: v for k, v in ver.items() if k != 'sample_ids'} for ver in info['versions']]
    for version in versions:
        # The old preview.wav is a nonverbal calibration signal. Never offer it
        # as the user's singing, including for libraries restored from a backup.
        folder = VOICES/info['id']/'versions'/version['id']
        version['resynthesis'] = (folder/'resynthesis.wav').is_file()
        version['distorted'] = (folder/'saturation.json').is_file()
    current = get_version(info)
    trained_on = set(current['sample_ids'] if current else [])
    prior = {ver['number']:ver for ver in info['versions']}
    inherited = set()
    branch = current
    while branch:
        inherited.update(branch['sample_ids'])
        parent = branch.get('parent')
        branch = prior.get(parent) if parent and parent < branch['number'] else None
    cuts = (info.get('reference') or {}).get('cuts',{})
    for s in samples:
        s.setdefault('guide_step', 'free')
        s.setdefault('guide_task', '')
        s['trained'] = s['id'] in trained_on
        s['reserved'] = round(cuts.get(s['id'],0)/RATE,3)
        remaining = round(s['usable']-s['reserved'],3)
        s['for_training'] = remaining if remaining >= .75 else 0
    enabled = [s for s in samples if s['enabled']]
    prefix = 'focus1-'+info['current']+'-'
    focus = [s for s in info['samples'] if s['enabled'] and s.get('guide_step') in SINGING
             and s.get('guide_task','').startswith(prefix)]
    return {**summary(info), 'samples':samples, 'versions':versions,
            'focus_pitch':dict(voiced=round(sum(s['voiced'] for s in focus),2),
                               upper=round(sum(sum(s['pitches'][55:]) for s in focus),2)),
            'report':info.get('report'), 'last_import':info['last_import'],
            'reference':info.get('reference'), 'enabled':len(enabled),
            'usable':round(sum(s['usable'] for s in enabled),2),
            'voiced':round(sum(s['voiced'] for s in enabled),2),
            'trainable':round(sum(s['for_training'] for s in enabled),2),
            'new_count':sum(not s['trained'] and s['for_training']>=.75 for s in enabled),
            'excluded_trained':sum(s['id'] in inherited and not s['enabled'] for s in samples)}


def save(info, analyze=False):
    if analyze:
        from sample_quality import pitch_report
        active = [row for row in info['samples'] if row['enabled']]
        # Conversational pitch is a poor guide to which sung notes still need coverage.
        # Keep the untagged workflow useful for libraries created before the guide.
        tagged = [row for row in active if row.get('guide_step') in SINGING]
        free = [row for row in active if row.get('guide_step', 'free') == 'free']
        bins = [0.] * 128
        for s in tagged or free:
            bins = [a+b for a,b in zip(bins, s['pitches'])]
        info['report'] = pitch_report(bins)
        info['report']['source'] = 'singing' if tagged else 'free' if free else 'none'
    info['updated'] = time.time()
    write(VOICES/info['id']/'info.json',info)


def activate(info, version):
    selected = get_version(info,version)
    if not selected or not (VOICES/info['id']/'versions'/version/'voice.safetensors').is_file():
        raise ValueError('找不到这一版音色，请检查备份。')
    info.update(current=version, epochs=selected['total_epochs'], duration=selected['duration'])
    save(info)


def _sample(info, key):
    row = next((s for s in info['samples'] if s['id'] == key), None)
    if not row:
        raise ValueError('没有找到这条录音。')
    return row


def include(info, key, enabled):
    _sample(info, key)['enabled'] = enabled
    save(info,analyze=True)


def label(info, key, step):
    if step not in GUIDE_STEPS:
        raise ValueError('录音分类无效，请重新选择。')
    _sample(info, key)['guide_step'] = step
    # Existing version references, including the held-out cuts and key, are immutable.
    save(info, analyze=True)


def guide_labels(steps, count):
    if steps is None:
        return ['free'] * count
    if not isinstance(steps, list) or len(steps) != count:
        raise ValueError('录音分类数量与录音文件数量不一致，请重新选择。')
    if any(step not in GUIDE_STEPS for step in steps):
        raise ValueError('录音分类无效，请重新选择。')
    return steps


def task_labels(info, tasks, count):
    """Check task ownership against the bank loaded for this import."""
    if tasks is None:
        return [''] * count
    if not isinstance(tasks, list) or len(tasks) != count:
        raise ValueError('补录任务数量与录音数量不一致，请重新选择。')
    current = get_version(info)
    for task in tasks:
        if task == '':
            continue
        match = isinstance(task, str) and re.fullmatch(GUIDE_TASK_PATTERN, task)
        if not match:
            raise ValueError('补录任务无效，请重新选择。')
        if not current or match[1] != current['id']:
            raise ValueError('录音所属的音色版本已改变，请切回原版本再保存。')
    return tasks


def import_clips(info, inputs, names, work, progress, *, job_id=None, guide_steps=None, guide_tasks=None):
    from sample_quality import analyze
    from mixing import normalize, duration
    steps = guide_labels(guide_steps, len(inputs))
    tasks = task_labels(info, guide_tasks, len(inputs))
    dest = VOICES/info['id']/'samples'
    hashes = {s['digest'] for s in info['samples']}
    seen = set()
    for row in info['samples']:
        seen.update(read(dest/row['id']/'fingerprints.json'))
    pending, skipped = [], []
    # Keep indices aligned with the original upload, even for identical filenames.
    sample_ids = [''] * len(inputs)
    for i, path in enumerate(inputs):
        name = names[i] if i < len(names) else path.name
        def update(p, msg):
            progress((i+p)/len(inputs), f'分析录音 {i+1}/{len(inputs)} · {msg}')
        update(.01, '检查格式与重复内容')
        key = uid()
        folder = work/key
        folder.mkdir()
        try:
            src = normalize(path, folder/'source.wav', RATE, 1)
            with src.open('rb') as f:
                digest = hashlib.file_digest(f,'sha256').hexdigest()
            if digest in hashes:
                skipped.append(dict(index=i,name=name,reason='整段重复，已跳过'))
                continue
            stats = analyze(src, folder/'clean.wav', seen, lambda p,m:update(.05+.95*p,m))
            if not stats['usable'] or not (folder/'clean.wav').exists():
                skipped.append(dict(index=i,name=name,reason=''.join(stats['issues']) or '未发现清晰的独唱'))
                continue
            length = duration(folder/'clean.wav')
        except ValueError as exc:
            skipped.append(dict(index=i,name=name,reason=str(exc)[:160]))
            continue
        fingerprints = list(stats['fingerprints'])
        seen.update(fingerprints)
        write(folder/'fingerprints.json',fingerprints)
        hashes.add(digest)
        sample_ids[i] = key
        pending.append(dict(id=key, name=name, created=time.time(), enabled=True, digest=digest,
                            guide_step=steps[i], guide_task=tasks[i],
                            duration=round(float(stats['duration']),3), usable=round(length,3),
                            voiced=round(float(stats['voiced']),3), issues=list(stats['issues']),
                            pitches=[float(x) for x in stats['pitches']]))
    if not pending and not info['samples']:
        reason = skipped[0]['reason'] if skipped else '没有可用音频'
        raise ValueError('没有可收录的素材。'+reason.rstrip('。')+'。请换一段清晰的单人清唱。')
    dest.mkdir(parents=True,exist_ok=True)
    for row in pending:
        (work/row['id']).replace(dest/row['id'])
    info['samples'].extend(pending)
    info['last_import'] = dict(job_id=job_id, added=len(pending), seconds=round(sum(r['usable'] for r in pending),1),
                               skipped=skipped, sample_ids=sample_ids, at=time.time())
    save(info,analyze=True)
    return len(pending)


def prepare_reference(info, rows, work):
    """Freeze the reference and probe key at V1 so scores across versions are comparable."""
    import numpy as np
    import soundfile as sf
    root = VOICES/info['id']
    if info.get('reference'):
        ref = root/'reference.wav'
        if not ref.exists():
            raise ValueError('缺少固定参考录音。请从声音库备份恢复 reference.wav。')
        return info['reference'], ref
    # Prefer singing, then unclassified recordings, then speech. Preserve upload
    # order within each group, without reordering the actual training examples.
    available = [r for r in rows if r.get('enabled', True) and r['usable'] > 0]
    sung = [r for r in available if r.get('guide_step') in SINGING]
    free = [r for r in available if r.get('guide_step', 'free') == 'free']
    speech = [r for r in available if r.get('guide_step') == 'speech']
    total = sum(r['usable'] for r in available)
    if not total:
        raise ValueError('没有可用于音色对比的录音。请先启用录音或补录。')
    holdout = total >= 30
    goal = int(RATE * min(15, max(8, total * .08), total))
    parts, cuts = [], {}
    for row in sung + free + speech:
        with sf.SoundFile(root/'samples'/row['id']/'clean.wav') as f:
            take = min(len(f),goal)
            if 0 < len(f)-take < RATE:
                take = len(f)
            parts.append(f.read(take,dtype='float32'))
        if holdout:
            cuts[row['id']] = take
        goal -= take
        if goal <= 0:
            break
    samples = np.concatenate(parts)
    ref = work/'reference.wav'
    sf.write(ref, samples, RATE, subtype='PCM_24')
    # A single short syllable is unreliable. Use the singing median once there
    # are at least three voiced seconds, otherwise retain the all-clip fallback.
    pitches = np.sum([row['pitches'] for row in sung],axis=0)
    if pitches.sum() < 3:
        pitches = np.sum([row['pitches'] for row in available],axis=0)
    midpoint = int(np.searchsorted(np.cumsum(pitches),pitches.sum()/2)) if pitches.sum() else 64
    # The bundled synthetic phrase is sung around MIDI 64.
    octave = -1 if midpoint < 58 else (1 if midpoint > 70 else 0)
    return dict(held_out=holdout, cuts=cuts, seconds=round(len(samples)/RATE,2),octave=octave,
                source_ids=[row['id'] for row in (sung+free+speech)[:len(parts)]]), ref


def training_paths(info, rows, reference, work):
    """Include new and old material, spreading the hour budget over the whole corpus."""
    import soundfile as sf
    root = VOICES/info['id']/'samples'
    plan = []
    for row in rows:
        src = root/row['id']/'clean.wav'
        cut = reference['cuts'].get(row['id'],0)
        n = sf.info(src).frames-cut
        if n >= .75*RATE:
            plan.append((row,src,cut,n))
    total = sum(n for _,_,_,n in plan)
    if total < 15*RATE:
        raise ValueError('筛选并留出参考录音后，可训练素材不足 15 秒。已保存录音，继续补录即可。')
    factor = min(1.,MAX_AUDIO/total)
    paths, used, frames = [], [], 0
    for row, src, cut, n in plan:
        size = int(n*factor)
        if size < RATE*.75:
            continue
        if cut or n!=size:
            out = work/(row['id']+'.wav')
            with sf.SoundFile(src) as f, sf.SoundFile(out,'w',RATE,1,subtype='FLOAT') as wav:
                # Sample evenly spaced complete phrases, avoiding abrupt cuts inside short clips.
                count = max(1,size//(25*RATE))
                for i in range(count):
                    length = (i+1)*size//count-i*size//count
                    f.seek(cut+i*n//count)
                    wav.write(f.read(length,dtype='float32'))
            src = out
        frames += size
        paths.append(src)
        used.append(row['id'])
    if frames < 15*RATE:
        raise ValueError('可训练的完整片段太短，请加入几段较长的清唱。')
    return paths, used, frames/RATE, factor < 1.


def resynthesize(folder, ref_audio, progress):
    """Render the bank's own fixed recording at its original pitch, independently of scoring."""
    import numpy as np
    import soundfile as sf
    from voice import convert
    target = folder/'resynthesis.wav'
    temp = folder/(uid()+'.wav')
    try:
        convert(ref_audio, folder/'voice.safetensors', temp, 0, .45, progress)
        original, rate = sf.read(ref_audio, dtype='float32')
        rendered, output_rate = sf.read(temp, dtype='float32')
        if (rate != RATE or rate != output_rate or original.shape != rendered.shape or
                not np.isfinite(rendered).all() or not np.max(np.abs(rendered)) > 1e-5):
            raise ValueError('同段试听与参考录音的格式或长度不一致。')
        # Match the recording's overall level for A/B without copying any input samples.
        gain = np.linalg.norm(original) / max(np.linalg.norm(rendered), 1e-8)
        rendered *= min(float(gain), .97 / np.max(np.abs(rendered)))
        sf.write(temp, rendered, rate, subtype='PCM_24')
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def evaluate_version(folder, reference, ref_audio, work, progress):
    """Keep the historical out-of-phrase metric separate from same-input playback."""
    import soundfile as sf
    from voice import convert
    probe = work/'probe.wav'
    with sf.SoundFile(ROOT/'demo/vocals.wav') as song:
        song.seek(int(.5*song.samplerate))
        sf.write(probe,song.read(12*song.samplerate,dtype='float32'),song.samplerate,subtype='PCM_24')
    convert(probe, folder/'voice.safetensors',folder/'preview.wav',reference['octave'],.45,
            lambda p,m:progress(p*.8,'计算跨旋律音色参考分 · '+m))
    progress(.85,'比较独立测试旋律和参考原声')
    from similarity import embedding, score
    value = float(score(embedding(ref_audio),embedding(folder/'preview.wav')))
    if not -1.00001 <= value <= 1.00001:
        raise ValueError('相似度数值异常。')
    return round(max(-1., min(1.,value)),4)


def train_version(info, opts, work, version_id, progress):
    rows = [s for s in info['samples'] if s['enabled']]
    if sum(r['usable'] for r in rows)<15:
        raise ValueError('已启用的清晰录音不足 15 秒。素材已保留，请补录或启用已有录音。')
    root = VOICES/info['id']
    parent = get_version(info)
    resume = None
    if parent and opts.get('training','resume') == 'resume':
        if (root/'versions'/parent['id']/'saturation.json').is_file():
            raise ValueError('这一版有严重失真，请选另一版继续，或从基础模型重新训练。')
        resume = root/'versions'/parent['id']/'training.pt'
        if not resume.is_file():
            raise ValueError('找不到本版训练状态。可选「从头训练」保留已有版本，用录音新练一版。')
    progress(.01,'准备新旧录音，分配训练与对比片段')
    reference, ref_audio = prepare_reference(info, rows, work)
    paths, used, seconds, sampled = training_paths(info,rows,reference,work)
    if shutil.disk_usage(root).free < (1.7e9 + seconds * 180000):
        raise ValueError('保存新版本的剩余磁盘空间不足。请腾出约 2 GB 空间再试。')
    staging = work/'version'
    staging.mkdir()
    progress(.025,'正在载入显卡和训练模型')
    from voice import train, VoiceDistortionError
    stats = train(paths, staging/'voice.safetensors', opts['epochs'],
                  lambda p,m:progress(.03+.82*p,m), resume=resume,
                  checkpoint=staging/'training.pt',cache_dir=root/'features')
    try:
        resynthesize(staging,ref_audio,lambda p,m:progress(.85+.075*p,'生成同段原调试听 · '+m))
    except VoiceDistortionError:
        raise
    except Exception:
        logging.exception('Reference resynthesis failed')
    similarity = None
    try:
        similarity = evaluate_version(staging,reference,ref_audio,work,lambda p,m:progress(.925+.065*p,m))
    except VoiceDistortionError:
        raise
    except Exception:
        # Preserve the full trained model even if the optional preview or embedding fails.
        logging.exception('Version evaluation failed')
    seq = max((v['number'] for v in info['versions']), default=0)+1
    ver = dict(id=version_id, number=seq, created=time.time(), parent=parent['number'] if resume else None,
               duration=round(seconds,2), sample_ids=used, sampled=sampled, score=similarity,
               preview=(staging/'preview.wav').is_file(), **stats)
    progress(.99,'根据清唱和同段换声校准个人调音')
    try:
        personal.calibrate(root,staging,ref_audio,[r for r in rows if r['id'] in used])
    except Exception:
        logging.exception('Personal tuning unavailable, keeping the trained model')
    progress(.995,'保存新版本，保留旧版本和全部素材')
    (root/'versions').mkdir(exist_ok=True)
    staging.replace(root/'versions'/version_id)
    if not info.get('reference'):
        ref_audio.replace(root/'reference.wav')
        info['reference'] = reference
    info['versions'].insert(0, ver)
    activate(info, version_id)
    return ver


def process(opts, inputs, work, job_id, progress):
    if opts.get('profile'):
        info = read(VOICES/opts['profile']/'info.json')
        if info.get('schema') != MANIFEST:
            raise ValueError('旧音色没有训练记录，请新建个人声音库。')
        if (opts['mode']=='train' or any(opts.get('guide_tasks') or [])) and opts.get('base',info['current'])!=info['current']:
            raise ValueError('当前音色版本已切换，请确认起点后再试。')
    else:
        info = new_profile(opts['name'])
        info['id'] = job_id
    limit = .15 if opts['mode']=='train' else .99
    if inputs:
        added = import_clips(info, inputs, opts.get('names',[]), work, lambda p,m:progress(limit*p,m),
                             job_id=job_id, guide_steps=opts.get('guide_steps'), guide_tasks=opts.get('guide_tasks'))
        if not added or opts['mode']=='ingest':
            return dict(profile=info['id'], added=added)
    else:
        task_labels(info, opts.get('guide_tasks'), 0)
        limit = 0
        added = 0
    ver = train_version(info, opts, work, job_id, lambda p,m:progress(limit+(1-limit)*p,m))
    return dict(profile=info['id'],voice=info['id'],trained=ver['number'],
                evaluated=ver['score'] is not None, added=added)
