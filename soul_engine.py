"""Offline SoulX-Singer-SVC inference, using the locally screened prompt library.

Use the upstream diffusion, encoder and vocoder checkpoint with 20 ms pitch
conditioning. Split long songs on the global pitch grid to avoid timing drift.
"""
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
CODE = BASE/'vendor'/'SoulX-Singer'
WEIGHTS = BASE/'models'/'SoulX-Singer'
CHECKPOINT = WEIGHTS/'model-svc.pt'
CONFIG = CODE/'soulxsinger'/'config'/'soulxsinger.yaml'
SR = 24000
HOP = 480


def ready():
    return (CONFIG.is_file() and (CODE/'soulxsinger/models/soulxsinger_svc.py').is_file()
            and (BASE/'models/rvc/rmvpe.pt').is_file() and
            all(p.is_file() and p.stat().st_size == size for p, size in
                [(CHECKPOINT, 2793965154), (WEIGHTS/'whisper-base.safetensors', 290403936)]))


class _Config(dict):
    def __getattr__(self, key):
        if key not in self:
            raise AttributeError(key)
        return self[key]


def _load(device):
    import torch
    import yaml
    if not ready():
        raise ValueError('缺少 SoulX 模型或编码器。请检查 models/SoulX-Singer 目录。')
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    from soulxsinger.models.soulxsinger_svc import SoulXSingerSVC
    cfg = _Config(yaml.safe_load(CONFIG.read_text(encoding='utf8')))
    cfg.model = _Config(cfg.model)
    cfg.audio = _Config(cfg.audio)
    cfg.model.flow_matching = _Config(cfg.model.flow_matching)
    cfg.model.flow_matching.sigma = float(cfg.model.flow_matching.sigma)
    # PyTorch's restricted tensor loader only. Refuse any missing or extra keys.
    state = torch.load(CHECKPOINT, weights_only=True, map_location='cpu', mmap=True)
    model = SoulXSingerSVC(cfg)
    model.load_state_dict(state['state_dict'], strict=True, assign=True)
    return model.eval().to(device)


def _windows(pitch, limit=1100):
    """Center boundaries on quiet regions. Extra context goes into inference only."""
    import numpy as np
    n, start = len(pitch), 0
    while n-start>limit:
        low = start + limit*2//3
        high = start + limit
        silent = pitch[low:high]<=0
        runs = np.flatnonzero(np.diff(np.r_[0,silent,0])).reshape(-1,2)
        end = high
        if len(runs):
            a,b = max(runs, key=lambda r: min(30,r[1]-r[0])+.01*r[1])
            end = low+(a+b)//2
        yield start,end
        start=end
    if n>start:
        yield start,n


def _pitch(predictor, samples, n):
    import numpy as np
    f = predictor.infer_from_audio(samples)
    if not np.all(np.isfinite(f)):
        raise ValueError('音高分析异常，请换一段清晰独唱。')
    return np.pad(f[:n], (0,max(0,n-len(f)))).astype('float32')


def _synthesize(model, device, prompt, source, pt_pitch, gt_pitch, octave, progress):
    import torch
    import numpy as np
    result = np.zeros(len(source), dtype='float32')
    weights = np.zeros_like(result)
    segments = list(_windows(gt_pitch))
    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)[None]
    voice = tensor(prompt)
    pt = tensor(pt_pitch)
    with torch.inference_mode():
        mel = model.mel(voice)
        for i,(a,b) in enumerate(segments):
            progress(i/len(segments), f'SoulX 正在演绎 · 第 {i+1} / {len(segments)} 段')
            # 600 ms context and 120 ms crossfades on each side of a cut.
            lo,hi = max(0,a-30),min(len(gt_pitch),b+30)
            if not np.any(gt_pitch[lo:hi]>0):
                continue
            left,right = max(0,a-6)*HOP,min(len(gt_pitch),b+6)*HOP
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device=='cuda'):
                audio = model.infer_segment(
                    pt_mel=mel, pt_wav=voice, gt_wav=tensor(source[lo*HOP:hi*HOP]),
                    pt_f0=pt, gt_f0=tensor(gt_pitch[lo:hi]),
                    pitch_shift=12*octave, n_steps=32, cfg=3.0)
            piece = audio.flatten()[left-lo*HOP:right-lo*HOP].float().cpu().numpy()
            if len(piece)!=right-left or not np.isfinite(piece).all():
                raise ValueError('SoulX 输出异常，请检查参考录音和原人声。')
            window = np.ones(len(piece),dtype='float32')
            if a:
                n=min(12*HOP,len(piece))
                window[:n] *= np.linspace(0,1,n)
            if b<len(gt_pitch):
                window[-12*HOP:] *= np.linspace(1,0,12*HOP)
            result[left:right] += piece*window
            weights[left:right] += window
    return result / np.maximum(weights,1.)


def convert(source, output, info, opts, progress):
    import numpy as np
    import soundfile as sf
    import torch
    from scipy import signal, ndimage
    from soul_reference import choose
    from soul_performance import shape_pitch
    from voice import RMVPE0Predictor, MODELS, DEVICE
    if DEVICE!='cuda':
        raise ValueError('请先检查 NVIDIA 显卡和驱动。本机 SoulX 演绎需要 CUDA。')
    progress(.01,'挑选清晰的参考录音')
    prompt, meta = choose(info, opts.get('reference',''))
    torch.manual_seed(47)
    prompt = prompt[:len(prompt)//HOP*HOP]
    with sf.SoundFile(source) as stream:
        if stream.samplerate!=44100 or stream.channels not in (1,2) or len(stream)<44100:
            raise ValueError('SoulX 需要至少一秒的已分离人声。')
        length = len(stream)
        mono = stream.read(dtype='float32',always_2d=True).mean(axis=1)
    if not np.isfinite(mono).all() or np.max(np.abs(mono))<.0002:
        raise ValueError('这段没有明显人声，请拖动播放进度或更换分轨。')
    mono *= .9 / max(.05, float(np.abs(mono).max()))
    n = (length+881)//882
    progress(.05,'分析清唱音域与原唱旋律')
    predictor = RMVPE0Predictor(MODELS/'rmvpe.pt',DEVICE)
    p = _pitch(predictor,signal.resample_poly(prompt,2,3),len(prompt)//240)
    if (p>0).sum()<60:
        raise ValueError('参考录音里清晰的有声音高太少，请换一段单人清唱。')
    f = _pitch(predictor,signal.resample_poly(mono,160,441),n*2)
    del predictor
    if (f>0).sum()<20:
        raise ValueError('这段没有检测到清晰的演唱，请把进度拖到主唱段落。')
    progress(.14,'整理音准和长音')
    shaped=shape_pitch(f,opts['performance'],opts['performance_amount'])
    aligned = signal.resample_poly(mono,80,147)
    aligned = np.pad(aligned,(0,n*HOP-len(aligned)))
    del mono
    progress(.19,'正在载入本机 SoulX 演绎模型')
    model = _load(DEVICE)
    result = _synthesize(model, DEVICE, prompt, aligned, p[::2],shaped[::2],
                         opts['octave'],lambda x,m: progress(.26+.66*x,m))
    progress(.94,'对齐原曲时长，保留换气与间奏')
    # Suppress invented sound in instrumental breaks, with soft edges around breaths.
    env = np.mean(aligned.reshape(-1,HOP)**2,axis=1)
    env = ndimage.maximum_filter1d(env,15)
    gate = np.clip((10*np.log10(env+1e-12)+68)/20,0,1)
    gate = ndimage.gaussian_filter1d(gate,2)
    result *= np.interp(np.arange(len(result)),(np.arange(n)+.5)*HOP,gate)
    # Use the same 40 kHz mono format as classic dry takes for preview and mixing.
    out = signal.resample_poly(result,5,3)[:round(length*40000/44100)]
    peak = float(np.max(np.abs(out)))
    if not np.isfinite(peak) or peak<.0002 or np.mean(out**2)<1.e-10:
        raise ValueError('生成的歌声过弱，请检查人声分轨和参考录音。')
    out *= .92/max(.1,peak)
    fade = np.linspace(0,1,320)
    out[:320] *= fade
    out[-320:] *= fade[::-1]
    sf.write(output,out,40000,subtype='PCM_24')
    progress(1.,'SoulX 歌声已生成')
    return meta
