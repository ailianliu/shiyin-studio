"""Offline Whisper Base content encoder for SoulX-Singer.

The frontend follows WhisperFeatureExtractor in Transformers v4.41.2 with
padding=False and truncation=False. SoulX pads the *log mel* representation,
then runs attention over the entire 30-second context, including that padding.
"""
import math
from pathlib import Path
from typing import Optional

import numpy as np
from safetensors import safe_open
from scipy.signal import resample_poly
import torch
from torch.nn import functional as F

from melbank import mel


WEIGHTS = Path(__file__).resolve().parent / 'models/SoulX-Singer/whisper-base.safetensors'
RATE = 16000
N_FFT = 400
HOP = 160
WHISPER_MEL_FRAMES = 3000


def _resample(samples, sr):
    """Polyphase implementation of the six-lobe, 0.99-rolloff Hann sinc filter."""
    if sr == RATE:
        return samples
    divisor = math.gcd(sr, RATE)
    up, down = RATE // divisor, sr // divisor
    cutoff = .99 / max(up, down)
    radius = math.ceil(6 / cutoff)
    x = np.arange(-radius, radius + 1) * cutoff
    taps = cutoff * np.sinc(x) * np.cos(np.clip(x, -6, 6) * (math.pi / 12))**2
    audio = resample_poly(samples.numpy(), up, down, axis=-1, window=taps.astype('float32'))
    return torch.from_numpy(audio)


def _frontend(samples, window, filters):
    """Batch of equally long 16 kHz float32 waveforms on CPU."""
    size = samples.shape[-1]
    # HF subsamples the unpadded sample mask every 160 samples. Its length can
    # exceed the STFT length by one when the last hop is incomplete.
    valid = min((size + 2*HOP - 1) // (2*HOP), WHISPER_MEL_FRAMES // 2)
    if size < HOP:
        return samples.new_zeros((len(samples), 80, WHISPER_MEL_FRAMES)), valid
    center = size > N_FFT // 2
    if not center:
        # torch.stft's default reflection padding needs a signal longer than
        # the half-window. Extend the same reflection for tiny final segments.
        period = 2*(size-1)
        idx = torch.arange(-N_FFT//2, size + N_FFT//2).remainder(period)
        samples = samples[:, torch.minimum(idx, period-idx)]
    spec = torch.stft(samples, N_FFT, HOP, window=window, center=center, return_complex=True)
    power = spec[..., :-1].abs().square()
    features = (filters @ power).clamp_min_(1.e-10).log10_()
    floor = features.amax(dim=(-1, -2), keepdim=True) - 8.
    features = (torch.maximum(features, floor) + 4.) * .25
    features = features[..., :WHISPER_MEL_FRAMES]
    return F.pad(features, (0, WHISPER_MEL_FRAMES - features.shape[-1])), valid


class WhisperEncoder:
    def __init__(self, device: Optional[str] = None) -> None:
        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.window = torch.hann_window(N_FFT, dtype=torch.float32, device='cpu')
        self.filters = torch.from_numpy(mel(sr=RATE, n_fft=N_FFT, n_mels=80))
        prefix = 'model.encoder.'
        with safe_open(str(WEIGHTS), framework='pt', device='cpu') as model:
            self.weights = {
                name[len(prefix):]: model.get_tensor(name).to(device)
                for name in model.keys() if name.startswith(prefix)
            }
        if self.weights['embed_positions.weight'].shape != (1500, 512):
            raise ValueError('Whisper 编码器权重与本机模型不匹配。')

    @torch.no_grad()
    def encode(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        """Return [batch, time, 512] at 50 Hz on the input waveform's device."""
        if wav.ndim == 1:
            wav = wav[None]
        if wav.ndim != 2 or not wav.numel() or sr <= 0:
            raise ValueError('语音编码需要非空的单声道音频和有效采样率。')
        # Match the upstream CPU feature extractor. Half-precision would lose
        # the low-energy floor of the log-mel transform under CUDA autocast.
        with torch.autocast('cpu', enabled=False):
            samples = _resample(wav.detach().to('cpu', torch.float32), int(sr))
            features, valid = _frontend(samples, self.window, self.filters)

        if self.weights['conv1.weight'].device != wav.device:
            self.weights = {name: v.to(wav.device) for name, v in self.weights.items()}
        w = self.weights

        def params(key):
            return w[key+'.weight'], w.get(key+'.bias')

        def norm(x, key):
            return F.layer_norm(x, (512,), *params(key))

        x = F.gelu(F.conv1d(features.to(wav.device), *params('conv1'), padding=1))
        x = F.gelu(F.conv1d(x, *params('conv2'), stride=2, padding=1))
        # Keep the residual stream in float32 even when projections use fp16.
        x = x.transpose(1, 2) + w['embed_positions.weight']
        batch, length, dim = x.shape
        for i in range(6):
            block = f'layers.{i}.'
            y = norm(x, block+'self_attn_layer_norm')
            qkv = [F.linear(y, *params(block+'self_attn.'+key+'_proj'))
                   .view(batch, length, 8, 64).transpose(1, 2) for key in 'qkv']
            attn = F.scaled_dot_product_attention(*qkv).transpose(1, 2).reshape(batch, length, dim)
            x = x + F.linear(attn, *params(block+'self_attn.out_proj'))
            y = norm(x, block+'final_layer_norm')
            y = F.gelu(F.linear(y, *params(block+'fc1')))
            x = x + F.linear(y, *params(block+'fc2'))
        return norm(x, 'layer_norm')[:, :valid].contiguous()
