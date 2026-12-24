"""Inference for stereo Mel-Band (vocal) and Band-Split (duet) RoFormers.

Each band has its own projection and complex-valued output mask. Keep
normalization, residuals and the FFT in float32 even with half weights.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


RATE = 44100
FFT = 2048
HOP = 441
BANDS = 60


def _mel_slices():
    """Bin extents of overlapping Slaney filters, including DC and Nyquist."""
    log_step = np.log(6.4) / 27
    mels = np.linspace(0, 15 + np.log(RATE / 2000) / log_step, BANDS + 2)
    edges = np.where(mels < 15, 1000 * mels / 15, 1000 * np.exp(log_step * (mels - 15)))
    bins = np.fft.rfftfreq(FFT, 1 / RATE)
    starts = np.searchsorted(bins, edges[:-2], side="right")
    stops = np.searchsorted(bins, edges[2:], side="left")
    starts[0], stops[-1] = 0, len(bins)
    return [slice(int(a), int(b)) for a, b in zip(starts, stops)]


class VocalSeparator:
    def __init__(self, weights: Path, device: str):
        self._init(load_file(str(weights)), _mel_slices(), device, depth=6)

    def _init(self, state, bands, device, depth):
        self.depth = depth
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.params = {}
        for name, value in state.items():
            # The '.gamma' scales and rotary frequencies are used in fp32.
            dtype = self.dtype if name.endswith((".weight", ".bias")) else torch.float32
            self.params[name] = value.to(device=self.device, dtype=dtype)
        self.bands = bands
        counts = np.zeros(FFT // 2 + 1, np.float32)
        for i, region in enumerate(self.bands):
            if (region.stop - region.start) * 4 != self.params[f"band_split.to_features.{i}.0.gamma"].numel():
                raise ValueError("分离模型的频段配置不匹配，请重新安装模型。")
            counts[region] += 1
        self.counts = torch.tensor(counts, device=self.device).view(1, -1, 1, 1)
        self.window = torch.hann_window(FFT, device=self.device)
        self.rotations = {}

    def _linear(self, x, name):
        return F.linear(x.to(self.dtype), self.params[name + ".weight"], self.params.get(name + ".bias"))

    def _norm(self, x, name):
        return F.normalize(x.float(), dim=-1) * (x.size(-1) ** 0.5) * self.params[name + ".gamma"]

    def _rotate(self, x, name):
        n = x.shape[-2]
        key = (name, n)
        if key not in self.rotations:
            angles = torch.outer(torch.arange(n, device=self.device).float(), self.params[name + ".freqs"])
            self.rotations[key] = torch.polar(torch.ones_like(angles), angles)
        pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
        return torch.view_as_real(pairs * self.rotations[key]).flatten(-2).to(self.dtype)

    def _axial(self, x, name):
        attn = name + ".layers.0.0."
        ff = name + ".layers.0.1.net."
        normed = self._norm(x, attn + "norm")
        qkv = self._linear(normed, attn + "to_qkv").unflatten(-1, (3, 8, 64))
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        q = self._rotate(q, attn + "rotary_embed")
        k = self._rotate(k, attn + "rotary_embed")
        attended = F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
        gate = self._linear(normed, attn + "to_gates").sigmoid().unsqueeze(-1)
        x = x + self._linear((attended * gate).flatten(-2), attn + "to_out.0")
        hidden = F.gelu(self._linear(self._norm(x, ff + "0"), ff + "1"))
        x = x + self._linear(hidden, ff + "4")
        return self._norm(x, name + ".norm") if name + ".norm.gamma" in self.params else x

    @torch.inference_mode()
    def predict(self, stereo):
        """Stereo in and out, shape (samples, 2), one window per call."""
        audio = torch.as_tensor(stereo, device=self.device, dtype=torch.float32).T
        spec = torch.stft(audio, FFT, HOP, window=self.window, return_complex=True)
        # (time, frequency, left/right, real/imaginary)
        parts = torch.view_as_real(spec.permute(2, 1, 0)).contiguous()
        features = []
        for i, region in enumerate(self.bands):
            prefix = f"band_split.to_features.{i}."
            z = self._norm(parts[:, region].flatten(1), prefix + "0")
            features.append(self._linear(z, prefix + "1"))
        x = torch.stack(features, dim=1).float()
        for layer in range(self.depth):
            x = self._axial(x.transpose(0, 1).contiguous(), f"layers.{layer}.0")
            x = self._axial(x.transpose(0, 1).contiguous(), f"layers.{layer}.1")
        estimate = self._mask(x, parts).permute(2, 1, 0) * spec
        result = torch.istft(estimate, FFT, HOP, window=self.window, length=len(stereo))
        return result.T.contiguous().cpu().numpy()

    def _mask(self, x, parts):
        mask = torch.zeros_like(parts)
        for i, region in enumerate(self.bands):
            prefix = f"mask_estimators.0.to_freqs.{i}.0."
            z = self._linear(x[:, i], prefix + "0").tanh()
            z = self._linear(z, prefix + "2").tanh()
            z = F.glu(self._linear(z, prefix + "4"), dim=-1)
            mask[:, region] += z.view(-1, region.stop - region.start, 2, 2)
        return torch.view_as_complex(mask / self.counts)


class DuetSeparator(VocalSeparator):
    """aufr33 two-head BS-RoFormer. The caller verifies the exact checkpoint first."""
    def __init__(self, weights: Path, device: str):
        widths = [2]*24 + [4]*12 + [12]*8 + [24]*8 + [48]*8 + [128, 129]
        edges = np.cumsum([0] + widths).tolist()
        bands = [slice(a, b) for a, b in zip(edges, edges[1:])]
        state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
        self._init(state, bands, device, depth=8)

    def _head(self, x, head):
        outputs = []
        for i in range(len(self.bands)):
            prefix = f"mask_estimators.{head}.to_freqs.{i}.0."
            hidden = self._linear(x[:, i], prefix + "0").tanh()
            outputs.append(F.glu(self._linear(hidden, prefix + "2"), dim=-1))
        values = torch.cat(outputs, dim=1).float().view(x.shape[0], -1, 2, 2)
        return torch.view_as_complex(values)

    def _mask(self, x, parts):
        x = self._norm(x, "final_norm")
        male, female = self._head(x, 0), self._head(x, 1)
        # Project the two masks onto a sum of one. Assign more of the
        # reconstruction residual to the stronger voice in each TF bin.
        power = male.abs().square()
        share = power / (power + female.abs().square() + 1e-8)
        mask = male + (1 - male - female) * share
        mask[:, 0] = 0
        return mask
