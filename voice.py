"""Single-speaker RVC v2 at 40 kHz. Local Mac adaptation with portable checkpoints."""
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import random
from uuid import uuid4
import numpy as np
import soundfile as sf
from scipy import signal
from scipy.ndimage import uniform_filter1d
import torch
import torch.nn.functional as F
from safetensors import SafetensorError
from safetensors.torch import save_file, load_file

from contentvec import ContentVec
from devices import device_for
ROOT = Path(__file__).resolve().parent
RVC = ROOT / "vendor" / "Applio"
MODELS = ROOT / "models" / "rvc"
sys.path.insert(0, str(RVC))
from rvc.lib.predictors.RMVPE import RMVPE0Predictor
from rvc.lib.algorithm.synthesizers import Synthesizer
from rvc.lib.algorithm.discriminators import MultiPeriodDiscriminator
from rvc.lib.algorithm.commons import slice_segments
from rvc.train.losses import discriminator_loss, kl_loss, feature_loss, generator_loss
from rvc.train.mel_processing import spectrogram_torch, spec_to_mel_torch

DEVICE = device_for('rvc')
torch.set_num_threads(6)
torch.set_float32_matmul_precision("high")
SR = 40000
HOP = 400
CFG = json.loads((RVC / "rvc/configs/40000.json").read_text())
CFG["model"]["spk_embed_dim"] = 1
CHECKPOINT_FORMAT = 'single-rvc-v2-40k-v1'
FINETUNE_LR = 2.e-5
# Change this when changing preprocessing or the bundled encoders.
FEATURE_FORMAT = 'contentvec500-rmvpe-40k-v1'


def generator():
    return Synthesizer(1025, 32, sr=SR, use_f0=True, **CFG["model"])


def clean(y, sr):
    if not np.isfinite(y).all():
        raise ValueError("音频中有异常采样值，请重新导出录音。")
    return signal.sosfiltfilt(signal.butter(5, 48, 'highpass', fs=sr, output='sos'), y).astype('float32')


def regions(y):
    # 10 ms RMS blocks, split on pauses, retaining room for breaths and fricatives.
    n = len(y) // HOP
    rms = np.sqrt(np.mean(y[:n * HOP].reshape(n, HOP) ** 2, axis=1))
    if n < 75 or rms.max() < .0008:
        return
    active = np.flatnonzero(rms > max(.00045, np.percentile(rms, 95) * .028))
    if active.size == 0:
        return
    for run in np.split(active, np.where(np.diff(active) > 52)[0] + 1):
        a, b = max(0, run[0] - 15), min(n, run[-1] + 18)
        while b-a >= 75:
            end = b if b-a < 390 else a + 320
            clip = y[a*HOP:end*HOP]
            peak = np.max(np.abs(clip))
            if peak > .001:
                yield a, end, clip * (.75 / peak + .2)
            if end == b:
                break
            a = end - 25


def pitch_ids(f0):
    lo, hi = math.log1p(50/700), math.log1p(1100/700)
    return (1 + (torch.log1p(f0 / 700) - lo) * (254/(hi-lo))).clamp(1, 255).round().long()


class Extractor:
    def __init__(self):
        self.pitch = RMVPE0Predictor(MODELS / "rmvpe.pt", DEVICE)
        self.encoder = ContentVec(MODELS / "pytorch_model.bin", DEVICE)

    @torch.no_grad()
    def extract(self, samples):
        f0 = self.pitch.infer_from_audio(samples)
        # Ensure 50 Hz ContentVec frames line up with the 100 Hz pitch grid.
        n = len(samples) // 160
        x = torch.from_numpy(samples).to(DEVICE)[None]
        features = self.encoder(F.pad(x, (0, 240), mode="reflect"))[0]
        return features, torch.as_tensor(f0[:n], dtype=torch.float32, device=DEVICE)


def _save_atomic(path, data, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(uuid4().hex + '.tmp')
    try:
        writer(data, str(temp))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _feature_cache(track, cache_dir):
    if cache_dir is None:
        return None, {}
    # A re-created holdout cut can have a different WAV PEAK timestamp on each
    # run. Hash the decoded mono samples, never mutable container metadata.
    digest = hashlib.sha256()
    for block in track.blocks(8 * SR, dtype='float32'):
        digest.update(block)
    track.seek(0)
    cache = Path(cache_dir) / (digest.hexdigest() + '.safetensors')
    try:
        if cache.is_file():
            entries = load_file(str(cache))
            if FEATURE_FORMAT in entries:
                return cache, entries
    except (OSError, SafetensorError, ValueError):
        pass  # An interrupted or obsolete cache must not block training.
    return cache, {}


def dataset(paths, progress, cache_dir=None):
    extractor = None
    items, voiced = [], 0
    seconds = sum(sf.info(p).frames for p in paths) / SR
    if seconds > 3600:
        raise ValueError("一次训练可使用最多 60 分钟素材。请优先保留清晰的独唱。")
    done = 0
    for path in paths:
        with sf.SoundFile(path) as track:
            if track.samplerate != SR or track.channels != 1:
                raise ValueError("录音转码失败，请检查音频。")
            cache, entries = _feature_cache(track, cache_dir)
            dirty = False
            if entries:
                progress(.04 + .18*done/seconds, "复用录音的音色和旋律特征")
            for block_id, block in enumerate(track.blocks(60 * SR, dtype="float32")):
                if len(block) < SR//2:
                    continue
                seen = np.zeros(len(block)//HOP, dtype=bool)
                for a, end, y in regions(clean(block, SR)):
                    key = f'{block_id}_{a}_{end}'
                    feats, f0 = entries.get(key), entries.get(key + '_f0')
                    if (feats is None or f0 is None or feats.shape != ((end-a+1)//2, 768)
                            or f0.shape != (end-a,) or feats.dtype != torch.float32
                            or f0.dtype != torch.float32 or not torch.isfinite(feats).all()
                            or not torch.isfinite(f0).all()):
                        if extractor is None:
                            extractor = Extractor()
                        x = signal.resample_poly(y, 2, 5).astype('float32')
                        feats, f0 = (v.cpu().contiguous() for v in extractor.extract(x))
                        if cache is not None:
                            entries[key], entries[key + '_f0'] = feats, f0
                            dirty = True
                    active = (f0 > 0).numpy()
                    if active.sum() < 12:
                        continue
                    voiced += int((active & ~seen[a:end]).sum())
                    seen[a:end] |= active
                    items.append((torch.from_numpy(y), feats, f0))
                    if len(items) % 5 == 1:
                        progress(.04 + .18*min(1, (done + end/100) / seconds),
                                 f"提取音色和旋律 · 已找到 {voiced//100} 秒有效人声")
                done += len(block)/SR
        if dirty:
            entries[FEATURE_FORMAT] = torch.tensor(1)
            try:
                _save_atomic(cache, entries, save_file)
            except (OSError, SafetensorError) as error:
                print(f"本次无法缓存录音特征，将继续训练。{error}", flush=True)
    if voiced < 600:
        raise ValueError("检测到的有效人声不足 6 秒。请在安静环境中清唱，检查麦克风后重试。")
    return items, voiced/100


def spectrogram(y):
    return spectrogram_torch(y, 2048, HOP, 2048)


def mel(spec):
    return spec_to_mel_torch(spec, 2048, 125, SR, 0., None)


def batch(items):
    lengths = torch.tensor([len(z) for _, _, z in items], device=DEVICE)
    size = max(len(z) for _, _, z in items)
    y = torch.stack([F.pad(x, (0, size*HOP-len(x))) for x, _, _ in items]).to(DEVICE)
    pitch = torch.stack([F.pad(z, (0, size-len(z))) for _, _, z in items]).to(DEVICE)
    phones = torch.stack([F.pad(p.repeat_interleave(2, 0)[:len(z)], (0, 0, 0, size-len(z)))
                          for _, p, z in items]).to(DEVICE)
    return lengths, y, pitch, phones


def _cpu_snapshot(state):
    """Copy model and AdamW tensor state to CPU without mutating the live optimizer."""
    if torch.is_tensor(state):
        return state.detach().cpu()
    if isinstance(state, dict):
        result = state.copy()
        for key, value in state.items():
            result[key] = _cpu_snapshot(value)
        if hasattr(state, '_metadata'):
            result._metadata = state._metadata
        return result
    if isinstance(state, list):
        return [_cpu_snapshot(value) for value in state]
    return state


def _save_checkpoint(path, net, disc, opt_g, opt_d, epochs, steps):
    # Store only plain types and tensors so even the RNG can be loaded with
    # weights_only. The optimizer groups contain the already decayed next LR.
    algo, keys, pos, gauss, cached = np.random.get_state()
    _save_atomic(path, {
        'format': CHECKPOINT_FORMAT,
        'device': DEVICE,
        'generator': _cpu_snapshot(net.state_dict()), 'discriminator': _cpu_snapshot(disc.state_dict()),
        'optimizer_g': _cpu_snapshot(opt_g.state_dict()), 'optimizer_d': _cpu_snapshot(opt_d.state_dict()),
        'total_epochs': epochs, 'total_steps': steps,
        'random_state': random.getstate(),
        'numpy_rng': (algo, keys.tolist(), pos, gauss, cached),
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state() if DEVICE == 'cuda' else None,
        'mps_rng': torch.mps.get_rng_state() if DEVICE == 'mps' else None,
    }, torch.save)


def _restore_checkpoint(path, net, disc, opt_g, opt_d):
    try:
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['format'] != CHECKPOINT_FORMAT:
            raise ValueError("训练存档版本不兼容")
        epochs, steps = saved['total_epochs'], saved['total_steps']
        if not (type(epochs) is int and type(steps) is int and steps >= epochs > 0):
            raise ValueError("训练进度异常")
        net.load_state_dict(saved['generator'])
        disc.load_state_dict(saved['discriminator'])
        for opt, name in [(opt_g, 'optimizer_g'), (opt_d, 'optimizer_d')]:
            # load_state_dict decides where AdamW's step tensor lives from the
            # saved flags. Use the target backend's flags *before* that copy.
            for old, current in zip(saved[name]['param_groups'], opt.param_groups):
                for flag in ('fused', 'foreach', 'capturable'):
                    old[flag] = current[flag]
            opt.load_state_dict(saved[name])
            if not opt.state or not all(0 < g['lr'] <= 1.e-4 for g in opt.param_groups):
                raise ValueError("训练参数异常")
        algo, keys, pos, gauss, cached = saved['numpy_rng']
        np.random.set_state((algo, np.array(keys, dtype=np.uint32), pos, gauss, cached))
        random.setstate(saved['random_state'])
        torch.set_rng_state(saved['torch_rng'])
        # CUDA and Metal random states are not interchangeable. On a device
        # change keep the new accelerator's seed, preserving all portable state.
        if DEVICE == 'cuda' and saved.get('cuda_rng') is not None:
            torch.cuda.set_rng_state(saved['cuda_rng'])
        if DEVICE == 'mps' and saved.get('mps_rng') is not None:
            torch.mps.set_rng_state(saved['mps_rng'])
        return epochs, steps
    except (torch.cuda.OutOfMemoryError, MemoryError):
        raise
    except Exception as error:
        raise ValueError("无法读取续训存档。请改选有完整存档的版本，或从基础模型重新训练。") from error


class VoiceDistortionError(ValueError):
    """The raw decoder output is unusable before gain or encoding."""


def check_waveform(wave):
    """Detect finite-valued vocoder collapse before any volume normalization."""
    values = wave.detach().float()
    if not torch.isfinite(values).all():
        raise VoiceDistortionError('合成时出现无效数值，请使用其他版本。')
    fraction = (values.abs() >= .98).float().mean().item()
    if fraction > .08:
        raise VoiceDistortionError('模型输出严重失真，已停止。录音和旧版本仍在，请从基础模型重新训练。')
    return fraction


def _batch_size():
    override = os.getenv('SHIYIN_RVC_BATCH_SIZE')
    if override:
        try:
            if 1 <= int(override) <= 16:
                return int(override)
        except ValueError:
            pass
        raise ValueError('SHIYIN_RVC_BATCH_SIZE 需要是 1 到 16 之间的整数。')
    if DEVICE == 'cuda':
        return 8 if torch.cuda.mem_get_info()[0] > 11 * 1024**3 else 3
    if DEVICE == 'mps':
        # Unified memory is shared with macOS. Leave headroom for the OS,
        # optimizer, FP32 discriminator activations and the CPU-side dataset.
        budget = torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
        return 8 if budget >= 24 * 1024**3 else (4 if budget >= 10 * 1024**3 else 2)
    return 3


def _discriminator_precision():
    if DEVICE == 'cuda' and torch.cuda.is_bf16_supported():
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return nullcontext()


def train(paths, output, epochs, progress, *, resume=None, checkpoint=None, cache_dir=None):
    """Train additional epochs on exactly the supplied selection, optionally resuming.

    The inference-only output is separate from the full epoch-boundary checkpoint.
    cache_dir holds per-recording features, never prior versions' training sets.
    """
    if type(epochs) is not int or epochs < 1:
        raise ValueError("训练轮数必须是正整数。")
    if any(Path(p).resolve() == Path(output).resolve() for p in (resume, checkpoint) if p is not None):
        raise ValueError("续训存档和导出音色必须分别保存。")
    progress(.02, "正在分析录音，检查可复用的特征" if cache_dir else "载入 ContentVec 和 RMVPE，分析你的录音")
    samples, voiced = dataset(list(paths), progress, cache_dir)
    progress(.23, "正在恢复上版模型和训练进度" if resume is not None else "准备 40 kHz 训练模型")
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    elif DEVICE == 'mps':
        torch.mps.empty_cache()
    # Encoder creation on cache misses must not change the generator's seed.
    random.seed(109)
    np.random.seed(109)
    torch.manual_seed(109)
    net, disc = generator(), MultiPeriodDiscriminator()
    for model, filename in [(net, 'f0G40k.pth'), (disc, 'f0D40k.pth')]:
        if resume is None:
            w = torch.load(MODELS / filename, map_location='cpu', weights_only=True)['model']
            if model is net:
                w['emb_g.weight'] = net.emb_g.weight.detach().clone()
            model.load_state_dict(w)
            del w
        model.train().to(DEVICE)
    opts = [torch.optim.AdamW(m.parameters(), lr=FINETUNE_LR, betas=(.8,.99), eps=1.e-8,
                              fused=DEVICE == 'cuda') for m in (net, disc)]
    opt_g, opt_d = opts
    prior_epochs, prior_steps = 0, 0
    if resume is not None:
        prior_epochs, prior_steps = _restore_checkpoint(resume, net, disc, opt_g, opt_d)
        for opt in opts:
            for group in opt.param_groups:
                group['lr'] = min(FINETUNE_LR,group['lr'])
    bsize = _batch_size()
    print(f'RVC training device={DEVICE} batch_size={bsize} samples={len(samples)}', flush=True)
    batches = math.ceil(len(samples)/bsize)
    total = batches * epochs
    step = 0
    started = time.monotonic()
    for epoch in range(1, epochs+1):
        # Start from the same canonical order on either side of a checkpoint.
        items = samples.copy()
        random.shuffle(items)
        for j in range(0, len(items), bsize):
            lengths, y, pitch, phones = batch(items[j:j+bsize])
            spec = spectrogram(y)
            sid = torch.zeros_like(lengths)
            opt_g.zero_grad(set_to_none=True)
            opt_d.zero_grad(set_to_none=True)
            # Preserve precision at the vocoder's tanh and its mel gradients.
            fake, ids, _, mask, (_, zp, mp, lp, _, lq) = net(
                phones, lengths, pitch_ids(pitch), pitch, spec, lengths, sid)
            real = slice_segments(y, ids*HOP, 12800)[:, None]
            with _discriminator_precision():
                dr, df, _, _ = disc(real, fake.detach())
                loss_d = discriminator_loss(dr, df)[0]
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 100., error_if_nonfinite=True)
            opt_d.step()
            disc.requires_grad_(False)
            loss_mel = 45 * F.l1_loss(mel(spectrogram(fake[:,0].float())),
                                     mel(spectrogram(real[:,0].float())))
            loss_kl = kl_loss(zp.float(), lq.float(), mp.float(), lp.float(), mask.float())
            with _discriminator_precision():
                _, df, fr, ff = disc(real, fake)
                loss_g = generator_loss(df)[0] + feature_loss(fr, ff) + loss_mel + loss_kl
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 500., error_if_nonfinite=True)
            opt_g.step()
            disc.requires_grad_(True)
            step += 1
            if step == 1 or step % 5 == 0 or step == total:
                clipped = check_waveform(fake)
                if step == 1 or step % 50 == 0 or step == total:
                    print(f'step {step} mel={loss_mel.item():.3f} kl={loss_kl.item():.3f} '
                          f'rms={fake.detach().float().square().mean().sqrt().item():.4f} '
                          f'saturation={clipped:.5f}', flush=True)
                loss = loss_g.detach().item()
                if not math.isfinite(loss) or not math.isfinite(loss_d.detach().item()):
                    raise ValueError("训练出现不稳定的数值，请检查是否有爆音或损坏的录音，再重新训练。")
                eta = (time.monotonic()-started) * (total-step) / step
                hint = f" · 约剩 {math.ceil(eta/60)} 分钟" if step >= 10 and eta > 60 else ""
                stage = f"续训第 {epoch}/{epochs} 轮 · 累计 {prior_epochs+epoch} 轮" if resume is not None else f"训练第 {epoch}/{epochs} 轮"
                progress(.24 + .74*step/total, f"{stage} · {step}/{total} 步{hint}")
        for opt in opts:
            for group in opt.param_groups:
                group['lr'] *= .999875
    # Test the actual inference path as well as the posterior used during training.
    devices = [torch.cuda.current_device()] if DEVICE == 'cuda' else ([0] if DEVICE == 'mps' else [])
    with torch.no_grad(), torch.random.fork_rng(devices=devices, device_type=DEVICE):
        net.eval()
        sample = max(samples, key=lambda item: int((item[2] > 0).sum()))
        lens, _, fundamental, ph = batch([sample])
        test = net.infer(ph, lens, pitch_ids(fundamental), fundamental, torch.zeros_like(lens))[0]
        check_waveform(test)
        net.train()
    total_epochs, total_steps = prior_epochs + epochs, prior_steps + step
    if checkpoint is not None:
        progress(.985, "保存模型和下一次续训所需的进度")
        _save_checkpoint(checkpoint, net, disc, opt_g, opt_d, total_epochs, total_steps)
    progress(.99, "保存你的音色与检索特征")
    bank = torch.cat([p for _, p, _ in items])
    if len(bank) > 50000:
        bank = bank[torch.randperm(len(bank))[:50000]]
    state = {k:v.cpu().contiguous() for k,v in net.state_dict().items() if not k.startswith('enc_q.')}
    state['features'] = bank.half().contiguous()
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise ValueError("模型参数异常，未保存，请使用清晰录音重新训练。")
    save_file(state, str(output), metadata={'version':'RVCv2-40k', 'epochs':str(total_epochs),
                                           'steps':str(total_steps)})
    return {'voiced': round(voiced,1), 'steps':step, 'epochs':epochs,
            'total_epochs':total_epochs, 'total_steps':total_steps, 'resumed':resume is not None}


def _load_singer(model_path):
    state = load_file(str(model_path))
    bank = state.pop('features').float().to(DEVICE)
    net = generator()
    del net.enc_q
    net.load_state_dict(state)
    net.eval().to(DEVICE)
    return net, bank


def _sing(net, bank, phones, f0, blend):
    n = len(f0)
    if blend > 0:
        # Top-8 inverse-distance retrieval. Bound the temporary distance matrix.
        neighbors = []
        for q in phones.split(128):
            dist, idx = torch.cdist(q, bank).topk(min(8,len(bank)), largest=False)
            weights = (dist.clamp_min(.01)**-4)
            weights /= weights.sum(dim=1,keepdim=True)
            neighbors.append((bank[idx] * weights.unsqueeze(-1)).sum(dim=1))
        strength = torch.where(f0[::2] > 0, blend, blend*.28).unsqueeze(1)
        phones = torch.lerp(phones, torch.cat(neighbors), strength)
    phones = phones.repeat_interleave(2, 0)[:n]
    return net.infer(phones[None], torch.tensor([n], device=DEVICE),
                     pitch_ids(f0)[None], f0[None], torch.zeros(1,device=DEVICE,dtype=torch.long))[0]


class PatchSinger:
    """Render a short contextual replacement with an explicit 100 Hz melody."""
    @torch.inference_mode()
    def __init__(self, model_path):
        self.net, self.bank = _load_singer(model_path)
        self.encoder = ContentVec(MODELS / "pytorch_model.bin", DEVICE)

    @torch.inference_mode()
    def __call__(self, samples, hz, blend):
        if len(samples) != 160*len(hz) or len(hz) % 2:
            raise ValueError('局部换声片段与音高长度不匹配。')
        torch.manual_seed(47)
        x = torch.from_numpy(clean(samples, 16000)).to(DEVICE)[None]
        x *= min(5., .92/max(.001, x.abs().max().item()))
        phones = self.encoder(F.pad(x, (0, 240), mode="reflect"))[0]
        f0 = torch.as_tensor(hz, dtype=torch.float32, device=DEVICE)
        out = _sing(self.net, self.bank, phones, f0, blend)
        check_waveform(out)
        return out[0,0].float().cpu().numpy()


@torch.inference_mode()
def convert(source, model_path, output, octave, blend, progress):
    progress(.01, "载入本地音色")
    torch.manual_seed(47)
    ext = Extractor()
    net, bank = _load_singer(model_path)
    y, rate = sf.read(source, dtype='float32', always_2d=True)
    src = y.mean(axis=1)
    del y
    x = clean(signal.resample_poly(src, 16000, rate).astype('float32'), 16000)
    x *= min(5., .92/max(.001, float(np.abs(x).max())))
    frames = math.ceil(len(x)/160)
    context, chunk, overlap = 100, 1200, 20
    padded = np.pad(x, (context*160, context*160 + frames*160-len(x)), mode='reflect')
    result = np.zeros(frames*HOP, dtype='float32')
    for start in range(0, frames, chunk):
        end = min(frames, start+chunk+overlap)
        part = padded[start*160:(end+context*2)*160]
        phones, f0 = ext.extract(part)
        f0 *= 2.0 ** octave
        n = len(f0)
        out = _sing(net, bank, phones, f0, blend)
        check_waveform(out[:,:,context*HOP:(n-context)*HOP])
        line = out[0,0,context*HOP:(n-context)*HOP].float().cpu().numpy()
        if start:
            m = min(len(line), overlap*HOP)
            fade = np.linspace(0, 1, m, dtype='float32')
            line[:m] = (result[start*HOP:start*HOP+m]*(1-fade) + line[:m]*fade)
        result[start*HOP:end*HOP] = line
        progress(.08 + .9 * end/frames, f"替换歌声 · {min(end,frames)//100} / {frames//100} 秒")
        if end == frames:
            break
    # Transfer local dynamics, attenuating residual noise during instrumental breaks.
    rms = np.sqrt(np.mean(np.pad(x, (0,frames*160-len(x))).reshape(-1,160)**2, axis=1))
    pred = np.sqrt(np.mean(result.reshape(-1,HOP)**2, axis=1))
    level = uniform_filter1d(rms, 17)
    gain = np.clip((level / (uniform_filter1d(pred, 17) + .0001)) ** .72, 0, 2.5)
    gain *= np.clip(level / max(.0006, level.max()*.009), 0, 1)
    line_gain = np.linspace(0, 1, HOP, endpoint=False, dtype='float32')
    delta = np.diff(gain, append=gain[-1])
    result.reshape(-1,HOP)[:] *= gain[:,None]+delta[:,None]*line_gain
    result = result[:round(len(src)*SR/rate)]
    if not np.isfinite(result).all() or np.max(np.abs(result)) < 1e-5:
        raise ValueError("没有生成有效歌声，请确认人声轨里有清晰独唱。")
    result *= min(3., .94 / np.max(np.abs(result)))
    sf.write(str(output), result, SR, subtype='PCM_24')
