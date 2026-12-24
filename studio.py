"""Local-only web application. No external model calls or analytics."""
from contextlib import asynccontextmanager
import asyncio
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Annotated, Literal
import urllib.request
import webbrowser

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, ValidationError
import uvicorn

from library import DATA, JOBS, PROJECTS, ROOT, VOICES, catalog, uid, read, write
import duet
import keyfit
import profiles
from personal import Refinement, Beauty, SaveTuning, save_custom


PORT = 17866
URL = f'http://127.0.0.1:{PORT}'
lock = threading.Lock()
current = None
child = None
HIDDEN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
WEB = ROOT / 'web'


class VocalStyle(BaseModel):
    music_db: float = Field(0,ge=-24,le=12)
    vocal_db: float = Field(0,ge=-24,le=12)
    reverb: int = Field(12,ge=0,le=100)
    delay_ms: int = Field(0,ge=-1000,le=1000)
    beauty: Beauty = 'off'
    beauty_amount: int = Field(45, ge=0, le=100)
    refine: Refinement = Field(default_factory=Refinement)


class Audition(VocalStyle):
    compare: Literal['auto','mix','vocal','beauty'] = 'auto'
    both: bool = Field(False,strict=True)
    project: str = Field(pattern='^[0-9a-f]{32}$')
    take: str = Field('vocals', pattern='^(vocals|[0-9a-f]{32})$')
    position: float = Field(0., ge=0., le=3601.)


class Settings(VocalStyle):
    mode: Literal['ingest','train','split','cover','mix']
    duet: Literal['all','male'] = 'all'
    engine: Literal['rvc'] = 'rvc'
    guide_steps: list[profiles.GuideStep] | None = Field(None, max_length=150)
    guide_tasks: list[Annotated[str, Field(pattern=profiles.GUIDE_TASK_PATTERN)]] | None = Field(None, max_length=150)
    profile: str = Field('', pattern='^([0-9a-f]{32})?$')
    base: str = Field('', pattern='^([0-9a-f]{32})?$')
    training: Literal['resume','fresh'] = 'resume'
    source: Literal['file','demo','tracks'] = 'file'
    project: str = Field('', pattern='^([0-9a-f]{32})?$')
    voice: str = Field('', pattern='^([0-9a-f]{32})?$')
    take: str = Field('', pattern='^(vocals|[0-9a-f]{32})?$')
    name: str = Field('',max_length=36)
    epochs: Literal[15,60,120] = 60
    blend: float = Field(.45,ge=0,le=.85)
    octave: Literal[-1,0,1] = 0
    key_mode: Literal['original','auto','manual'] = 'original'
    semitones: int = Field(0,ge=-11,le=11,strict=True)
    format: Literal['wav','mp3'] = 'wav'


def get_device():
    try:
        return subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total',
            '--format=csv,noheader,nounits'], creationflags=HIDDEN, timeout=6).decode().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return 'CPU'


device = get_device()


def stop_worker():
    with lock:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()


@asynccontextmanager
async def lifespan(app):
    # A track change closes the browser's previous Range request on Windows.
    loop = asyncio.get_running_loop()
    def on_disconnect(loop, ctx):
        if isinstance(ctx.get("exception"), ConnectionResetError) and "_call_connection_lost" in ctx.get('message',''):
            return
        loop.default_exception_handler(ctx)
    loop.set_exception_handler(on_disconnect)
    yield
    stop_worker()


app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


@app.middleware("http")
async def local(request: Request, call_next):
    if request.headers.get('host') != f'127.0.0.1:{PORT}' or (
            request.method != "GET" and request.method != "HEAD" and
            (request.headers.get('origin',URL) != URL or request.headers.get("X-Studio") != "local")):
        return JSONResponse({'detail':'只允许本机工作室访问。'},403)
    if int(request.headers.get("content-length") or 0) > 2*1024**3:
        return JSONResponse({'detail':'一次导入的文件总大小不能超过 2 GB。'},413)
    response = await call_next(request)
    response.headers['Cache-Control'] = 'no-store'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Cross-Origin-Resource-Policy'] = 'same-origin'
    response.headers['Content-Security-Policy'] = ("default-src 'self'; media-src 'self' blob:; img-src 'self' data:; "
        "style-src 'self' 'unsafe-inline'; frame-src https://music-tw.line.me; "
        "object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
    return response


@app.get('/')
def index():
    return FileResponse(WEB/'index.html')


app.mount('/static', StaticFiles(directory=WEB), name='static')


def check_id(value):
    if not re.fullmatch('[0-9a-f]{32}',value):
        raise HTTPException(404,'找不到文件。')


def worker_status():
    if current is None:
        return None
    job = JOBS / current
    # Job logs can be cleared independently of the project and voice libraries.
    def load_record(name):
        try:
            return read(job / name)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
    request = load_record('request.json')
    active = child is not None and child.poll() is None
    if not request and not active:
        return None
    status = dict(id=current, mode=request.get('mode'), percent=0, message='准备开始处理')
    status.update(load_record('progress.json'))
    if active:
        return dict(status, state='running')
    result = load_record('result.json')
    if result:
        status.update(result)
        if status.get('ok'):
            status.update(percent=100, message='已完成')
    else:
        status['message']='任务意外中止，请检查任务日志。'
    if (PROJECTS / current / 'info.json').exists():
        status['project'] = current
    if request.get('mode') in ('train','ingest'):
        key = request.get('profile') or current
        if (VOICES/key/'info.json').is_file():
            status['profile'] = key
    return dict(status,state='done' if status.get('ok') else 'error')


@app.get('/api/state')
def state():
    with lock:
        status = worker_status()
    banks = catalog(VOICES)
    return dict(app='singing-studio',device=device,voices=[profiles.summary(v) for v in banks],
                projects=catalog(PROJECTS),job=status,duet=dict(ready=duet.ready()),range_tone=True,key_shift=True)


@app.get('/api/job')
def job_state():
    with lock:
        return worker_status()


def profile_info(key):
    check_id(key)
    try:
        info = read(VOICES/key/'info.json')
    except (OSError,json.JSONDecodeError):
        raise HTTPException(404, '找不到声音库，请刷新后重试。')
    if info.get('schema') != profiles.MANIFEST or info.get('id') != key:
        raise HTTPException(400, '这是独立音色，没有可追加的录音库。')
    return info


@app.get('/api/voices/{key}')
def details(key: str):
    return profiles.view(profile_info(key))


@app.post('/api/voices/{key}/personal')
def personal_settings(key: str, request: SaveTuning):
    with lock:
        info = profile_info(key)
        if request.version != info['current'] or not profiles.get_version(info):
            raise HTTPException(409,'演唱音色版本已改变，请刷新后重试。')
        folder = VOICES/key/'versions'/request.version
        try:
            personal = save_custom(folder,request.settings)
        except ValueError as exc:
            raise HTTPException(400,str(exc)) from exc
        except OSError as exc:
            raise HTTPException(500,'无法保存个人调音，请检查本机磁盘空间。') from exc
        return dict(personal=personal)


def _edit_profile(key, item, edit, *args):
    check_id(item)
    with lock:
        if child and child.poll() is None:
            raise HTTPException(409,'请等当前任务结束后再操作。')
        info = profile_info(key)
        try:
            edit(info, item, *args)
        except ValueError as exc:
            raise HTTPException(400,str(exc))
        return profiles.view(info)


@app.post('/api/voices/{key}/{action}/{item}')
def change_profile(key: str, action: Literal['activate','enable','disable'], item: str):
    if action == 'activate':
        return _edit_profile(key, item, profiles.activate)
    return _edit_profile(key, item, profiles.include, action == 'enable')


@app.post('/api/voices/{key}/label/{item}/{step}')
def label_recording(key: str, item: str, step: profiles.GuideStep):
    return _edit_profile(key, item, profiles.label, step)


@app.get('/recordings/{key}/{kind}/{item}')
def recording(key:str, kind:Literal['reference','preview','clean','source'], item:str):
    check_id(item)
    info = profile_info(key)
    root = VOICES/key
    if kind == 'reference' and item==key and info.get('reference'):
        path = root/'reference.wav'
    elif kind == 'preview' and profiles.get_version(info,item):
        path = root/'versions'/item/'resynthesis.wav'
    elif kind in ('clean','source') and any(row['id']==item for row in info['samples']):
        path = root/'samples'/item/(kind+'.wav')
    else:
        raise HTTPException(404)
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path,media_type='audio/wav')


@app.get('/audio/{project}/{filename}')
def audio(project:str, filename:str):
    if project == 'demo' and filename == 'song.wav':
        return FileResponse(ROOT/'demo/song.wav', media_type="audio/wav")
    check_id(project)
    if not re.fullmatch(r'((song|vocals|music|(?:(?:polished|refined|male|female|music|partner)-)?[0-9a-f]{32})\.wav|mix-[0-9a-f]{32}\.(wav|mp3))',filename):
        raise HTTPException(404)
    if filename.startswith(('music-', 'partner-')):
        manifest = PROJECTS/project/'info.json'
        take = filename.split('-',1)[1][:-4]
        if not manifest.is_file() or not any(
                v.get('take') == take and v.get('semitones')
                and (filename.startswith('music-') or v.get('duet')=='male')
                for v in read(manifest)['versions']):
            raise HTTPException(404)
    elif filename.startswith(('male-', 'female-')):
        manifest = PROJECTS/project/'info.json'
        take = filename.split('-',1)[1][:-4]
        if not manifest.is_file() or not any(v.get('duet') == 'male' and v.get('take') == take
                                             for v in read(manifest)['versions']):
            raise HTTPException(404)
    elif filename.startswith(('polished-', 'refined-')):
        manifest = PROJECTS/project/'info.json'
        field = filename.split('-',1)[0]
        if not manifest.is_file() or not any(v.get(field) == filename for v in read(manifest)['versions']):
            raise HTTPException(404)
    path = PROJECTS/project/filename
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type='audio/wav' if filename.endswith('.wav') else 'audio/mpeg')


preview_lock = threading.Lock()
refining_preview = False


def classic_take(folder, take):
    if take and take != 'vocals':
        for row in reversed(read(folder/'info.json')['versions']):
            if row['take'] == take and row.get('engine','rvc') == 'rvc':
                return row
    raise HTTPException(400, '此版本无法直接修音，请先用训练好的音色生成翻唱。')


@app.post('/api/audition')
def audition(s: Audition):
    global refining_preview
    refine = s.refine.preset != 'off'
    if s.both and s.compare not in ('mix','vocal'):
        raise HTTPException(400,'双模式试听只适用于 AI 修音。')
    if s.compare in ('mix','vocal') and not refine:
        raise HTTPException(400,'请开启 AI 修音后再试听对比。')
    if (not refine or s.compare=='beauty') and (s.beauty == 'off' or not s.beauty_amount):
        raise HTTPException(400,'请先选择一种美化风格并调高强度。')
    if not preview_lock.acquire(blocking=False):
        raise HTTPException(409,'正在准备上一段试听，请稍后再试。')
    try:
        folder = PROJECTS/s.project
        with lock:
            if not (folder/'info.json').is_file():
                raise HTTPException(404, '请先打开一个已分轨的作品。')
            if s.take != 'vocals' and not any(v['take']==s.take for v in read(folder/'info.json')['versions']):
                raise HTTPException(404, '找不到对应的原始歌声，请重新打开作品。')
            if refine:
                if child is not None and child.poll() is None:
                    raise HTTPException(409, '请等当前任务结束后再试听修音效果。')
                origin = classic_take(folder, s.take)
                refining_preview = True
        from audition import render_pair
        params = dict(refine=s.refine.model_dump(), origin=origin) if refine else {}
        if refine and origin.get('duet') == 'male':
            reference, partner = duet.paths(folder, s.take)
            params.update(reference=reference, partner=partner)
        if refine and origin.get('semitones'):
            params['backing'] = folder/f'music-{s.take}.wav'
            if origin.get('duet') == 'male':
                params['partner'] = folder/f'partner-{s.take}.wav'
        if s.compare!='auto':
            params.update(compare=s.compare, both=s.both, mix_options=s.model_dump(
                include={'music_db','vocal_db','reverb','delay_ms'}))
        before, after, start_time, *other = render_pair(folder/(s.take+'.wav'),s.position,
                                                        s.beauty,s.beauty_amount,**params)
        headers = {'X-Before-Bytes': str(len(before)), 'X-Start-Seconds': str(start_time),
                   'Cache-Control': 'no-store'}
        if other:
            headers['X-Pair-Bytes'] = str(len(before)+len(after))
            headers['X-Other-Before-Bytes'] = str(len(other[0]))
        return Response(b''.join((before,after,*other)),media_type='application/octet-stream',headers=headers)
    except (ValueError, OSError, RuntimeError) as exc:
        msg = str(exc) if isinstance(exc,ValueError) else '试听处理失败，请检查人声音轨。'
        raise HTTPException(400,msg) from exc
    finally:
        if refine:
            with lock:
                refining_preview = False
        preview_lock.release()


def cleanup(proc, work):
    proc.wait()
    shutil.rmtree(work,ignore_errors=True)


def start(settings, files):
    global current, child
    s = settings
    if s.key_mode != 'original' and (s.mode!='cover' or s.octave!=0):
        raise HTTPException(400,'整曲变调只适用于生成翻唱，不能叠加人声八度。')
    if s.key_mode != 'manual' and s.semitones:
        raise HTTPException(400,'请先选择手动变调，再指定半音数。')
    if s.duet == 'male':
        if s.mode != 'cover':
            raise HTTPException(400,'请在制作翻唱时选择「只换男声」。重混会沿用原来的换声范围。')
        if not duet.ready():
            raise HTTPException(400,duet.INSTALL)
    if not 0 <= len(files) <= 150:
        raise HTTPException(400,'一次最多导入 150 段录音。')
    if s.guide_steps is not None and len(s.guide_steps) != len(files):
        raise HTTPException(400, '录音分类数量与录音文件数量不一致，请重新选择。')
    if s.guide_tasks is not None and len(s.guide_tasks) != len(files):
        raise HTTPException(400, '补录任务数量与录音数量不一致，请重新选择。')
    guided = any(s.guide_tasks or [])
    if guided and (s.mode not in ('ingest','train') or not s.profile):
        raise HTTPException(400, '补录任务只适用于已训练的个人声音库。')
    if s.mode in ('ingest','train'):
        if s.profile:
            info = profile_info(s.profile)
            if (s.mode=='train' or guided) and s.base != info['current']:
                raise HTTPException(409, '当前版本已改变，请先确认要使用的音色版本。')
            if guided:
                try:
                    profiles.task_labels(info, s.guide_tasks, len(files))
                except ValueError as exc:
                    raise HTTPException(409, str(exc)) from exc
        elif not s.name.strip():
            raise HTTPException(400,'请先给声音库起个名字。')
        if not files and (not s.profile or s.mode=='ingest'):
            raise HTTPException(400,'请先添加录音。')
        if not s.profile and any(p['name'].casefold()==s.name.strip().casefold() for p in catalog(VOICES)):
            raise HTTPException(400,'同名声音库已经存在，请在顶部选择该库追加，或换个名字。')
        s.name = s.name.strip()
    elif s.project:
        if files or s.mode == 'split' or not (PROJECTS/s.project/'info.json').is_file():
            raise HTTPException(400,'请重新从作品库打开歌曲。')
        if s.mode == 'mix' and s.take not in ('vocals',''):
            if not any(v['take']==s.take for v in read(PROJECTS/s.project/'info.json')['versions']):
                raise HTTPException(400,'请重新选择人声。')
    else:
        if len(files) != dict(demo=0,tracks=2,file=1)[s.source]:
            raise HTTPException(400,'请添加对应的音频。')
        s.take = ''
    if s.refine.preset != 'off':
        if s.mode == 'mix' and s.project:
            classic_take(PROJECTS/s.project, s.take)
        elif s.mode != 'cover' or s.engine != 'rvc':
            raise HTTPException(400, '请先生成翻唱，再对「新歌声」进行 AI 修音。')
    if s.mode == 'cover':
        manifest = VOICES/s.voice/'info.json'
        if not s.voice or not manifest.is_file() or not profiles.model_path(read(manifest)).is_file():
            raise HTTPException(400,'请选择已训练的音色。')
        if s.key_mode == 'auto':
            profile = read(manifest)
            try:
                keyfit.voice_range(profile,profiles.get_version(profile))
            except ValueError as exc:
                raise HTTPException(400,str(exc)) from exc
    if sum(f.size or 0 for f in files) > 2*1024**3:
        raise HTTPException(400,'一次导入请控制在 2 GB 以内。')
    opts = s.model_dump()
    if s.mode in ('ingest','train'):
        opts['names'] = [Path(f.filename or '录音').name[:120] for f in files]
    opts["title"] = (Path(files[0].filename or "录音").stem[:72] if files else "晴窗 · 合成试音")
    with lock:
        if refining_preview:
            raise HTTPException(409,'本机正在准备修音试听，请稍等。')
        if child is not None and child.poll() is None:
            raise HTTPException(409,'本机正在处理另一项任务，请稍等。')
        job = JOBS/uid()
        work = job/'work'
        work.mkdir(parents=True)
        try:
            for i,f in enumerate(files):
                suffix = Path(f.filename or 'sound.wav').suffix.lower()
                if not re.fullmatch(r'\.[a-z0-9]{1,8}',suffix):
                    suffix = '.audio'
                with (work/f'input{i:03d}{suffix}').open('wb') as dst:
                    shutil.copyfileobj(f.file,dst,1024*1024)
            write(job/'request.json',opts)
            with (job/'log.txt').open('wb') as log:
                proc = subprocess.Popen([sys.executable,'-X','utf8','-u',str(ROOT/'worker.py'),job.name],
                    cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=HIDDEN,stdin=subprocess.DEVNULL)
        except Exception:
            shutil.rmtree(work,ignore_errors=True)
            raise
        current, child = job.name, proc
        threading.Thread(target=cleanup,args=(proc,work),daemon=True).start()
        return worker_status()


@app.post('/api/start')
async def submit(request:Request):
    async with request.form(max_files=150,max_fields=4) as form:
        try:
            s = Settings.model_validate_json(form.get('settings',''))
        except (ValidationError,ValueError):
            raise HTTPException(400,'设置有误，请检查音色名称或混音参数。')
        files = form.getlist('files')
        if any(not hasattr(f,'file') for f in files):
            raise HTTPException(400,'需要音频文件。')
        return await run_in_threadpool(start,s,files)


@app.post('/api/cancel/{jid}')
def cancel(jid:str):
    with lock:
        if jid == current and child and child.poll() is None:
            child.terminate()
            child.wait()
            if not (JOBS/jid/'result.json').exists():
                write(JOBS/jid/'result.json',dict(ok=False,message="任务已取消。"))
        return worker_status()


@app.post('/api/exit')
def close_app():
    with lock:
        if refining_preview or (child and child.poll() is None):
            raise HTTPException(409, '请先等待处理完成，或取消当前任务。')
        app.state.server.should_exit = True
    return {"ok":True}


@app.post('/api/archive/{kind}/{key}')
def archive(kind:Literal['project','voice'],key:str):
    check_id(key)
    with lock:
        if refining_preview or (child and child.poll() is None):
            raise HTTPException(409,'请等待当前任务完成后再移除。')
        folder = (VOICES if kind=='voice' else PROJECTS)/key
        if not (folder/'info.json').exists():
            raise HTTPException(404,'找不到这一项。')
        dest = DATA/'archive'/kind
        dest.mkdir(parents=True,exist_ok=True)
        try:
            folder.rename(dest/key)
        except PermissionError:
            raise HTTPException(409,'文件正在使用中，请暂停播放后重试。')
    return {'ok':True}


def running():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(URL+'/api/state',timeout=.7) as response:
            return b'singing-studio' in response.read()
    except OSError:
        return False


def open_ui():
    for _ in range(60):
        if running():
            webbrowser.open(URL)
            return
        time.sleep(.2)


if __name__ == '__main__':
    os.chdir(ROOT)
    if running():
        if '--open' in sys.argv:
            webbrowser.open(URL)
        sys.exit(0)
    if '--open' in sys.argv:
        threading.Thread(target=open_ui,daemon=False).start()
    print("拾音工作室  "+URL+"    退出请按 Ctrl+C",flush=True)
    app.state.server = uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=PORT,
                                      timeout_graceful_shutdown=3, access_log=False,proxy_headers=False))
    app.state.server.run()
