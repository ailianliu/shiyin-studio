"""Small inference-only Torch implementation for FunASR's CAM++ checkpoint.

Architecture adapted from FunASR/3D-Speaker (see LICENSE and README.md).
"""
import math

import torch
import torch.nn.functional as F


def log_mel(samples):
    """16 kHz, Kaldi-style 25 ms Povey windows with a 10 ms stride."""
    frames = samples.unfold(0, 400, 160)
    frames = frames - frames.mean(1, keepdim=True)
    prior = torch.cat((frames[:, :1], frames[:, :-1]), dim=1)
    window = torch.hann_window(400, periodic=False).pow(0.85)
    power = torch.fft.rfft((frames - 0.97 * prior) * window, n=512).abs().square()
    # 80 triangular filters. Interpolate on the mel scale, omitting Nyquist.
    low = 1127 * math.log1p(20 / 700)
    high = 1127 * math.log1p(8000 / 700)
    edges = low + torch.arange(82) * ((high - low) / 81)
    bins = 1127 * torch.log(1 + (torch.arange(256)[:, None] * 31.25) / 700)
    rising = (bins - edges[:-2]) / (edges[1:-1] - edges[:-2])
    falling = (edges[2:] - bins) / (edges[2:] - edges[1:-1])
    energies = power[:, :-1] @ torch.minimum(rising, falling).clamp_min(0)
    features = energies.clamp_min(torch.finfo(torch.float32).eps).log()
    return features - features.mean(0)


class CAMPlus:
    def __init__(self, params):
        self.params = params

    def _bn(self, x, name):
        p = self.params
        return F.batch_norm(x, p[name + ".running_mean"], p[name + ".running_var"],
                            p.get(name + ".weight"), p.get(name + ".bias"))

    def _conv2(self, x, name, index, stride=1):
        y = F.conv2d(x, self.params[name + f".conv{index}.weight"], stride=(stride, 1), padding=1)
        return self._bn(y, name + f".bn{index}")

    def _front(self, x):
        # Reduce only the frequency dimension in the residual CNN.
        x = self._conv2(x, "head", 1).relu()
        for layer in (1, 2):
            for block in (0, 1):
                prefix = f"head.layer{layer}.{block}"
                residual = x
                if block == 0:
                    w = self.params[prefix + ".shortcut.0.weight"]
                    residual = self._bn(F.conv2d(x, w, stride=(2, 1)), prefix + ".shortcut.1")
                hidden = self._conv2(x, prefix, 1, stride=2-block).relu()
                x = (residual + self._conv2(hidden, prefix, 2)).relu()
        return self._conv2(x, "head", 2, stride=2).relu().flatten(1, 2)

    def _conv(self, x, name, **opts):
        return F.conv1d(x, self.params[name + ".weight"], self.params.get(name + ".bias"), **opts)

    def _cam(self, x, prefix, dilation):
        hidden = self._bn(x, prefix + ".nonlinear1.batchnorm").relu()
        hidden = self._conv(hidden, prefix + ".linear1")
        hidden = self._bn(hidden, prefix + ".nonlinear2.batchnorm").relu()
        cam = prefix + ".cam_layer"
        local = self._conv(hidden, cam + ".linear_local", padding=dilation, dilation=dilation)
        # Compute gates once per 100-frame span, then broadcast them in time.
        pooled = F.avg_pool1d(hidden, 100, 100, ceil_mode=True) + hidden.mean(-1, keepdim=True)
        gate = self._conv(self._conv(pooled, cam + ".linear1").relu(), cam + ".linear2").sigmoid()
        return local * gate.repeat_interleave(100, dim=-1)[..., :local.size(-1)]

    @torch.inference_mode()
    def __call__(self, waveform):
        x = self._front(log_mel(waveform).T[None, None])
        x = self._conv(x, "xvector.tdnn.linear", padding=2, stride=2)
        x = self._bn(x, "xvector.tdnn.nonlinear.batchnorm").relu()
        for i, (depth, dilation) in enumerate(((12, 1), (24, 2), (16, 2)), start=1):
            for j in range(1, depth + 1):
                branch = self._cam(x, f"xvector.block{i}.tdnnd{j}", dilation)
                x = torch.cat((x, branch), dim=1)
            x = self._bn(x, f"xvector.transit{i}.nonlinear.batchnorm").relu()
            x = self._conv(x, f"xvector.transit{i}.linear")
        x = self._bn(x, "xvector.out_nonlinear.batchnorm").relu()
        stats = torch.cat((x.mean(dim=-1), x.std(dim=-1)), dim=1)
        y = self._conv(stats.unsqueeze(-1), "xvector.dense.linear").squeeze(-1)
        return self._bn(y, "xvector.dense.nonlinear.batchnorm")[0]
