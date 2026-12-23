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
from typing import Literal
import urllib.request
import webbrowser

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, ValidationError, model_validator
import uvicorn

from library import DATA, JOBS, PROJECTS, ROOT, VOICES, catalog, uid, read, write
import profiles
import soul_reference
import soul_engine

PORT = 17866
URL = f'http://127.0.0.1:{PORT}'
lock = threading.Lock()
current = None
child = None
HIDDEN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
WEB = ROOT / 'web'


class Refinement(BaseModel, extra="forbid"):
    preset: Literal['off','auto','natural','studio','strong'] = 'off'
    tune: int = Field(35, ge=0, le=100, strict=True)
    stability: int = Field(40, ge=0, le=100, strict=True)
    vibrato: int = Field(90, ge=0, le=100, strict=True)
    level: int = Field(45, ge=0, le=100, strict=True)
    breath: int = Field(30, ge=0, le=100, strict=True)
    repair: bool = Field(True, strict=True)

    @model_validator(mode='before')
    @classmethod
    def defaults(cls, obj):
        if isinstance(obj, dict):
            for key, values in [('auto', (45,40,98,35,22)), ('natural', (20,25,100,25,15)), ('strong', (65,70,80,60,45))]:
                if obj.get('preset') == key:
                    return {**dict(zip(('tune','stability','vibrato','level','breath'),values)), **obj}
        return obj


class VocalStyle(BaseModel):
    beauty: Literal['off','natural','warm','bright'] = 'off'
    beauty_amount: int = Field(45, ge=0, le=100)
    refine: Refinement = Field(default_factory=Refinement)


class Audition(VocalStyle):
    saved_version: str = Field('',pattern='^([0-9a-f]{32})?$')
    project: str = Field(pattern='^[0-9a-f]{32}$')
    take: str = Field('vocals', pattern='^(vocals|[0-9a-f]{32})$')
    position: float = Field(0., ge=0., le=3601.)


class Settings(VocalStyle):
    mode: Literal['ingest','train','split','cover','mix','soul_preview']
    engine: Literal['rvc','soulx'] = 'rvc'
    reference: str = Field('',pattern='^([0-9a-f]{32})?$')
    performance: Literal['original','steady','expressive'] = 'expressive'
    performance_amount: int = Field(65,ge=0,le=100)
    position: float = Field(0.,ge=0.,le=3601.)
    guide_steps: list[profiles.GuideStep] | None = Field(None, max_length=150)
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
    music_db: float = Field(0,ge=-24,le=12)
    vocal_db: float = Field(0,ge=-24,le=12)
    reverb: int = Field(12,ge=0,le=100)
    delay_ms: int = Field(0,ge=-1000,le=1000)
    format: Literal['wav','mp3'] = 'wav'


from devices import describe
device = describe()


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
    prune_previews()
    yield
    stop_worker()
    prune_previews()


app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


@app.middleware("http")
async def local(request: Request, call_next):
    if request.headers.get('host') != f'127.0.0.1:{PORT}' or (
            request.method != "GET" and request.method != "HEAD" and
            (request.headers.get('origin',URL) != URL or request.headers.get("X-Studio") != "local")):
        return JSONResponse({'detail':'只允许本机工作室访问。'},403)
    if request.url.path.startswith('/api/timbre/') and request.headers.get('sec-fetch-site')=='cross-site':
        return JSONResponse({'detail':'请在拾音工作台内导出音色。'},403)
    if int(request.headers.get("content-length") or 0) > 2*1024**3:
        return JSONResponse({'detail':'一次导入的文件总大小不能超过 2 GB。'},413)
    response = await call_next(request)
    response.headers['Cache-Control'] = 'no-store'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Cross-Origin-Resource-Policy'] = 'same-origin'
    response.headers['Content-Security-Policy'] = ("default-src 'self'; media-src 'self' blob:; img-src 'self' data:; "
        "style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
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
    ready = soul_engine.ready()
    soul = dict(ready=ready, message='' if ready else '请先安装或修复本机 SoulX 模型。',
                voices=[dict(id=v['id'],name=v['name'],demo=v.get('demo',False),samples=clips)
                        for v in banks if (clips:=soul_reference.choices(v))])
    return dict(app='singing-studio',pid=os.getpid(),device=device,voices=[profiles.summary(v) for v in banks],
                projects=catalog(PROJECTS),job=status,soul=soul)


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


@app.get('/api/timbre/{key}')
def export_timbre(key:str, version:str=''):
    from portable import get_export
    try:
        path, filename = get_export(key,version)
        return FileResponse(path,filename=filename,media_type='application/octet-stream')
    except ValueError as exc:
        raise HTTPException(400,str(exc)) from exc
    except OSError as exc:
        raise HTTPException(404,'没有找到可导出的音色。') from exc


@app.post('/api/timbre')
async def import_timbre(request:Request):
    from portable import MAX_BYTES, import_voice
    from tempfile import TemporaryDirectory
    size = int(request.headers.get("content-length") or 0)
    if not 8 < size <= MAX_BYTES:
        raise HTTPException(413,'请选择不超过 180 MB 的拾音音色文件。')
    def publish(path,name):
        with lock:
            if refining_preview or (child and child.poll() is None):
                raise HTTPException(409, '请等待当前任务完成。')
            return import_voice(path,name)
    try:
        import urllib.parse
        name=urllib.parse.unquote(request.headers.get('X-Voice-Name',''),errors='strict')
        with TemporaryDirectory(dir=DATA,prefix='.new-voice-') as tmp:
            file=Path(tmp)/'upload.safetensors'
            with file.open('xb') as f:
                async for chunk in request.stream():
                    if f.tell()+len(chunk)>size:
                        raise HTTPException(413,'音色文件超出预期大小。')
                    f.write(chunk)
                if f.tell()!=size:
                    raise ValueError('音色文件未传输完整。')
            key=await run_in_threadpool(publish,file,name)
        return {'voice':key}
    except ValueError as exc:
        raise HTTPException(400,str(exc)) from exc
    except OSError as exc:
        raise HTTPException(400,'无法保存音色，请检查可用空间。') from exc


@app.get('/api/voices/{key}')
def details(key: str):
    return profiles.view(profile_info(key))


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
    if not re.fullmatch(r'((song|vocals|music|(?:(?:polished|refined)-)?[0-9a-f]{32})\.wav|mix-[0-9a-f]{32}\.(wav|mp3))',filename):
        raise HTTPException(404)
    if filename.startswith(('polished-', 'refined-')):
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
    raise HTTPException(400, '录音室精修需要经典翻唱的「新歌声」，请选择经典翻唱版本。')


@app.post('/api/audition')
def audition(s: Audition):
    global refining_preview
    refine = s.refine.preset != 'off'
    if not s.saved_version and not refine and (s.beauty == 'off' or not s.beauty_amount):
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
            if s.saved_version:
                item = next((v for v in read(folder/'info.json')['versions']
                             if v['id']==s.saved_version and v['take']==s.take), None)
                if not item or s.take=='vocals' or not (item.get('refined') or item.get('polished')):
                    raise HTTPException(404, '这一版还没有处理后的人声。')
                kind = 'polished' if item.get('polished') else 'refined'
                filename = f'{kind}-{s.saved_version}.wav'
                if item[kind] != filename:
                    raise HTTPException(400,'保存的人声音轨不匹配。')
            elif refine:
                if child is not None and child.poll() is None:
                    raise HTTPException(409, '请等当前任务结束后再试听精修。')
                origin = classic_take(folder, s.take)
                refining_preview = True
        if s.saved_version:
            from audition import saved_pair
            before, after, start_time = saved_pair(folder/(s.take+'.wav'),folder/filename,s.position)
        else:
            from audition import render_pair
            params = dict(refine=s.refine.model_dump(), origin=origin) if refine else {}
            before, after, start_time = render_pair(folder/(s.take+'.wav'),s.position,s.beauty,s.beauty_amount,**params)
        return Response(before+after, media_type='application/octet-stream', headers={
            'X-Before-Bytes': str(len(before)), 'X-Start-Seconds': str(start_time)})
    except (ValueError, OSError, RuntimeError) as exc:
        msg = str(exc) if isinstance(exc,ValueError) else '试听处理失败，请检查人声音轨。'
        raise HTTPException(400,msg) from exc
    finally:
        if refine:
            with lock:
                refining_preview = False
        preview_lock.release()


@app.get('/api/soul_preview/{jid}/{filename}')
def soul_preview(jid:str, filename:str):
    check_id(jid)
    result = JOBS/jid/'result.json'
    path = JOBS/jid/'preview'/filename
    if filename not in ('vocal.wav','mix.wav') or not result.is_file() or not path.is_file():
        raise HTTPException(404)
    status = read(result)
    if not (status.get('ok') and status.get('preview')):
        raise HTTPException(404)
    return FileResponse(path,media_type='audio/wav')


def prune_previews():
    """Discard stale generated clips only. Never touch a song or a recording."""
    for folder in JOBS.glob('*/preview'):
        if not re.fullmatch('[0-9a-f]{32}',folder.parent.name):
            continue
        try:
            if folder.resolve()!=folder.absolute() or folder.stat().st_mtime>time.time()-86400:
                continue
            if read(folder.parent/'request.json').get('mode')!='soul_preview':
                continue
            for name in ('mix.wav','vocal.wav'):
                (folder/name).unlink(missing_ok=True)
            folder.rmdir()
        except (OSError, ValueError):
            continue


def cleanup(proc, work):
    proc.wait()
    shutil.rmtree(work,ignore_errors=True)


def start(settings, files):
    global current, child
    s = settings
    if s.mode=='soul_preview' and (s.engine!='soulx' or s.source=='tracks'):
        raise HTTPException(400,'请在工作台切换到 SoulX 演绎后试听。')
    if not 0 <= len(files) <= 150:
        raise HTTPException(400,'一次最多导入 150 段录音。')
    if s.guide_steps is not None and len(s.guide_steps) != len(files):
        raise HTTPException(400, '录音分类数量与录音文件数量不一致，请重新选择。')
    if s.mode in ('ingest','train'):
        if s.profile:
            info = profile_info(s.profile)
            if s.mode=='train' and s.base != info['current']:
                raise HTTPException(409, '当前版本已改变。请刷新后确认要从哪一版继续训练。')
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
            raise HTTPException(400, '请在经典翻唱或已有经典干声的重新混音中使用录音室精修。')
    if s.mode in ('cover','soul_preview') and s.engine=='soulx':
        if not soul_engine.ready():
            raise HTTPException(400,'本机 SoulX 模型尚未就绪，请检查安装。')
        manifest = VOICES/s.voice/'info.json'
        if not s.voice or not manifest.is_file():
            raise HTTPException(400,'请先选择一个有清唱录音的声音库。')
        bank = read(manifest)
        if bank.get('id') != s.voice or not any(
                clip['seconds']>=6 and (not s.reference or s.reference==clip['id'])
                for clip in soul_reference.choices(bank)):
            raise HTTPException(400,'请在当前声音库选择一段已启用、至少 6 秒的清唱。')
    elif s.mode == 'cover':
        manifest = VOICES/s.voice/'info.json'
        if not s.voice or not manifest.is_file() or not profiles.model_path(read(manifest)).is_file():
            raise HTTPException(400,'请选择已训练的音色。')
    if sum(f.size or 0 for f in files) > 2*1024**3:
        raise HTTPException(400,'一次导入请控制在 2 GB 以内。')
    opts = s.model_dump()
    if s.mode in ('ingest','train'):
        opts['names'] = [Path(f.filename or '录音').name[:120] for f in files]
    opts["title"] = (Path(files[0].filename or "录音").stem[:72] if files else "晴窗 · 合成试音")
    with lock:
        if refining_preview:
            raise HTTPException(409,'本机正在准备精修试听，请稍等。')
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


def seed_demo():
    # Only install the synthesized example when no copy or archive already exists.
    from tempfile import TemporaryDirectory
    key='0'*31+'1'
    source=ROOT/'demo'/'voice'
    dest=VOICES/key
    if (not (source/'voice.safetensors').is_file() or dest.exists()
            or (DATA/'archive'/'voice'/key).exists()):
        return
    with TemporaryDirectory(dir=DATA,prefix='.demo-') as temp:
        staged=Path(temp)/key
        shutil.copytree(source,staged)
        if not dest.exists():
            staged.rename(dest)


if __name__ == '__main__':
    os.chdir(ROOT)
    if running():
        if '--open' in sys.argv:
            webbrowser.open(URL)
        sys.exit(0)
    seed_demo()
    if '--open' in sys.argv:
        threading.Thread(target=open_ui,daemon=False).start()
    print("拾音工作室  "+URL+"    退出请按 Ctrl+C",flush=True)
    app.state.server = uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=PORT,
                                      timeout_graceful_shutdown=3, access_log=False,proxy_headers=False))
    app.state.server.run()
