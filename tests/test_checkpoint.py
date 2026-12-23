"""Fast CPU checks for epoch snapshots and content-addressed feature keys."""
import random
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

import voice


def pair():
    net, disc = torch.nn.Linear(2, 3), torch.nn.Linear(3, 1)
    opts = [torch.optim.AdamW(m.parameters(), lr=1.e-4) for m in (net, disc)]
    return net, disc, *opts


def advance(net, disc, opt_g, opt_d):
    for opt in (opt_g, opt_d):
        opt.zero_grad()
    x = torch.randn(4, 2) * random.random() + np.random.uniform()
    disc(net(x)).square().mean().backward()
    for opt in (opt_g, opt_d):
        opt.step()
        opt.param_groups[0]['lr'] *= .999875


class SnapshotTest(unittest.TestCase):
    def test_detects_finite_waveform_collapse_before_volume_normalization(self):
        clean = .92 * torch.sin(torch.linspace(0, 120, 8000))
        self.assertEqual(voice.check_waveform(clean), 0.)
        for failed in (torch.tanh(12 * clean), torch.full_like(clean, float('nan'))):
            with self.assertRaises(voice.VoiceDistortionError):
                voice.check_waveform(failed)

    def test_restored_next_step_matches_uninterrupted(self):
        self.enterContext(patch.object(voice, 'DEVICE', 'cuda'))
        states = random.getstate(), np.random.get_state(), torch.get_rng_state()
        self.addCleanup(random.setstate, states[0])
        self.addCleanup(np.random.set_state, states[1])
        self.addCleanup(torch.set_rng_state, states[2])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'训练.pt'
            continuous = pair()
            advance(*continuous)
            cuda = torch.tensor([1, 2, 3], dtype=torch.uint8)
            with patch.object(torch.cuda, 'get_rng_state', return_value=cuda):
                voice._save_checkpoint(path, *continuous, 1, 1)
            advance(*continuous)
            resumed = pair()
            with patch.object(torch.cuda, 'set_rng_state') as restore:
                self.assertEqual(voice._restore_checkpoint(path, *resumed), (1, 1))
                self.assertTrue(torch.equal(restore.call_args.args[0], cuda))
            advance(*resumed)
            for old, new in zip(continuous[:2], resumed[:2]):
                for a, b in zip(old.parameters(), new.parameters()):
                    self.assertTrue(torch.equal(a, b))
            path.write_bytes(b'incomplete')
            with self.assertRaisesRegex(ValueError, '续训存档'):
                voice._restore_checkpoint(path, *resumed)

    def test_portable_optimizer_and_rng(self):
        # Test Mac / CPU transfer and importing the old CUDA-only schema
        # without requiring either GPU on this test host.
        self.enterContext(patch.object(voice, 'DEVICE', 'mps'))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'transfer.pt'
            first = pair()
            advance(*first)
            state = torch.tensor([1, 2, 3], dtype=torch.uint8)
            with patch.object(torch.mps, 'get_rng_state', return_value=state), \
                 patch.object(torch.cuda, 'get_rng_state', side_effect=AssertionError):
                voice._save_checkpoint(path, *first, 1, 1)
            with patch.object(torch.mps, 'set_rng_state') as restore:
                voice._restore_checkpoint(path, *pair())
                self.assertTrue(torch.equal(restore.call_args.args[0], state))
            saved = torch.load(path, weights_only=True, map_location='cpu')
            del saved['device'], saved['mps_rng']
            saved['cuda_rng'] = state
            for name in ('optimizer_g', 'optimizer_d'):
                saved[name]['param_groups'][0]['fused'] = True
            torch.save(saved, path)
            for target in ('mps', 'cpu'):
                with patch.object(voice, 'DEVICE', target), \
                     patch.object(torch.mps, 'set_rng_state', side_effect=AssertionError), \
                     patch.object(torch.cuda, 'set_rng_state', side_effect=AssertionError):
                    resumed = pair()
                    self.assertEqual(voice._restore_checkpoint(path, *resumed), (1, 1))
                    for opt in resumed[2:]:
                        self.assertFalse(opt.param_groups[0]['fused'])
                    advance(*resumed)
                    self.assertEqual(next(iter(resumed[2].state.values()))['step'].item(), 2)

    def test_cache_identity_ignores_wav_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'切片.wav'
            def key():
                with sf.SoundFile(path) as audio:
                    cache, _ = voice._feature_cache(audio, root)
                    self.assertEqual(audio.tell(), 0)
                    return cache
            sf.write(path, np.zeros(voice.SR), voice.SR, subtype='FLOAT')
            first = key()
            sf.write(path, np.zeros(voice.SR), voice.SR, subtype='PCM_24')
            self.assertEqual(first, key())
            sf.write(path, np.ones(voice.SR), voice.SR, subtype='FLOAT')
            self.assertNotEqual(first, key())
