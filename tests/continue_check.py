r"""Offline incremental training check for MPS, CPU and CUDA, using synthetic audio.

Run from the project root with python -m tests.continue_check.
The checkpoints, cache, exported models and render live in a temporary folder.
"""
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file

from mixing import normalize
import voice


def progress(fraction, message):
    print(f'{fraction:.0%} {message}', flush=True)


def check_checkpoint(path, stats):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['format'] == voice.CHECKPOINT_FORMAT
    assert saved['total_steps'] == stats['total_steps']
    assert saved['total_epochs'] == stats['total_epochs']
    assert any(k.startswith('enc_q.') for k in saved['generator'])
    assert saved['discriminator']
    for name in ('optimizer_g', 'optimizer_d'):
        opt = saved[name]
        assert opt['state']
        lr = opt['param_groups'][0]['lr']
        assert abs(lr - voice.FINETUNE_LR * .999875**stats['total_epochs']) < 1.e-12
        for state in opt['state'].values():
            assert state['step'].item() == stats['total_steps']
            assert state['exp_avg'].shape == state['exp_avg_sq'].shape
    rng = {'mps':'mps_rng', 'cuda':'cuda_rng', 'cpu':'torch_rng'}[voice.DEVICE]
    return (saved['generator']['emb_g.weight'], saved['random_state'], saved[rng])


def run(root):
    source = voice.ROOT/'demo/vocals.wav'
    wave = normalize(source, root/'full.wav', 40000, 1)
    line, sr = sf.read(wave, dtype='float32')
    a, b = root/'a.wav', root/'b.wav'
    sf.write(a, line[:16*sr], sr, subtype='FLOAT')
    sf.write(b, line[16*sr:], sr, subtype='FLOAT')
    first, second = root/'first.pt', root/'second.pt'
    cache = root/'features'
    initial = voice.train([a], root/'a.safetensors', 1, progress, checkpoint=first, cache_dir=cache)
    print(initial, flush=True)
    assert not initial['resumed'] and initial['total_steps'] == initial['steps']
    assert initial['epochs'] == initial['total_epochs'] == 1
    before = check_checkpoint(first, initial)
    assert len(list(cache.glob('*.safetensors'))) == 1
    old_time = first.stat().st_mtime_ns
    with patch.object(voice, 'Extractor', side_effect=AssertionError('cache miss')):
        samples, seconds = voice.dataset([a], progress, cache)
        assert round(seconds, 1) == initial['voiced']

    updated = voice.train([a, b], root/'b.safetensors', 1, progress, resume=first,
                          checkpoint=second, cache_dir=cache)
    print(updated, flush=True)
    assert updated['resumed'] and updated['total_steps'] == initial['steps'] + updated['steps']
    assert updated['epochs'] == 1 and updated['total_epochs'] == 2
    assert updated['voiced'] > initial['voiced']
    assert first.stat().st_mtime_ns == old_time
    assert len(list(cache.glob('*.safetensors'))) == 2
    after = check_checkpoint(second, updated)
    assert not torch.equal(before[0], after[0])
    assert before[1] != after[1] and not torch.equal(before[2], after[2])
    exported = load_file(str(root/'b.safetensors'))
    assert torch.equal(exported['emb_g.weight'], after[0])
    assert not any(k.startswith('enc_q.') for k in exported)
    assert len(exported['features']) > sum(len(p) for _, p, _ in samples)
    del exported
    voice.convert(source, root/'b.safetensors', root/'out.wav', 0, .48, progress)
    out, sr = sf.read(root/'out.wav')
    assert sr == 40000 and len(out) == len(line) and np.isfinite(out).all()
    assert .001 < np.max(np.abs(out)) < 1
    print(f"PASS: {len(out)/sr:.1f}s, peak {np.max(np.abs(out)):.3f}, "
          f"checkpoint {second.stat().st_size/1024**2:.1f} MiB")


if __name__ == '__main__':
    (voice.ROOT / '.cache').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=voice.ROOT / '.cache') as tmp:
        run(Path(tmp))
