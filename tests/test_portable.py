"""Offline import/export checks. Synthetic tensors only, no personal library."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

import library
import portable
import profiles
import voice

META = dict(version='RVCv2-40k', epochs='3', steps='9')


class PortableVoiceTest(unittest.TestCase):
    def setUp(self):
        temp = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root = temp / 'voices'
        self.root.mkdir()
        self.source = temp / 'upload.tmp'
        self.enterContext(patch.object(library, 'VOICES', self.root))
        self.enterContext(patch.object(profiles, 'VOICES', self.root))

    def test_import_export_real_layout(self):
        with torch.random.fork_rng(devices=[]), patch.object(voice, 'DEVICE', 'cpu'):
            torch.manual_seed(21)
            net = voice.generator()
            del net.enc_q
            state = net.state_dict()
            state['features'] = torch.randn(40, 768, dtype=torch.float16)
            save_file(state, str(self.source), metadata=META)
            key = portable.import_voice(self.source, ' 晴窗 1 ')
            self.assertRegex(key, '^[0-9a-f]{32}$')
            info = library.read(self.root/key/'info.json')
            self.assertNotIn('schema', info)
            self.assertEqual((info['name'], info['epochs'], info['steps']), ('晴窗 1', 3, 9))
            self.assertEqual(set(p.name for p in (self.root/key).iterdir()), {'info.json','voice.safetensors'})
            path, filename = portable.get_export(key)
            self.assertEqual(path, profiles.model_path(info))
            self.assertEqual(filename, '拾音-晴窗 1.safetensors')
            self.assertTrue(self.source.is_file())
            self.assertFalse(self.source.samefile(path))
            singer, features = voice._load_singer(path)
            self.assertTrue(torch.equal(features, state['features'].float()))
            for k, t in singer.state_dict().items():
                self.assertTrue(torch.equal(t, state[k]))
            with self.assertRaises(ValueError):
                portable.import_voice(self.source, '晴窗 1')
            with self.assertRaises(ValueError):
                portable.get_export(key, library.uid())
            self.assertEqual(len(list(self.root.iterdir())), 1)

    def test_invalid_inputs_never_published(self):
        self.source.write_bytes(b'\x80\x04invalid')
        with patch.object(torch, 'load', side_effect=AssertionError):
            with self.assertRaises(ValueError):
                portable.import_voice(self.source, '测试')
        for name in ('', '   ', 'a'*37, 'a\nb', 'a\u202eb'):
            with self.assertRaisesRegex(ValueError, '名称'):
                portable.import_voice(self.source, name)
        with self.source.open('wb') as f:
            f.truncate(portable.MAX_BYTES + 1)
        with self.assertRaises(ValueError):
            portable.import_voice(self.source, '测试')
        self.assertEqual(list(self.root.iterdir()), [])

    def test_bad_tensor_files(self):
        with patch.object(portable, '_shapes', return_value={'w':[1]}):
            ok = {'w':torch.ones(1), 'features':torch.ones(1,768,dtype=torch.float16)}
            for wrong in [dict(META, version='other'), dict(META, extra='text'), dict(META, epochs='100'),
                          dict(META, steps='9.2'), dict(META, steps='9'*50), {}]:
                save_file(ok, str(self.source), metadata=wrong)
                with self.assertRaises(ValueError):
                    portable.import_voice(self.source, '测试')
            for bad in [{'rogue':torch.ones(1)}, {'w':torch.ones(2)}, {'w':torch.ones(1).half()},
                        {'w':torch.tensor([float('nan')])}, {'features':torch.ones(1,768)},
                        {'features':torch.zeros(0,768).half()}, {'features':torch.zeros(10,64).half()},
                        {'features':torch.full((1,768),float('inf')).half()}]:
                save_file({**ok, **bad}, str(self.source), metadata=META)
                with self.assertRaises(ValueError):
                    portable.import_voice(self.source, '测试')
            save_file(ok, str(self.source), metadata=META)
            with patch.object(library, 'write', side_effect=OSError):
                with self.assertRaises(OSError):
                    portable.import_voice(self.source, '测试')
            self.assertEqual(list(self.root.iterdir()), [])
            self.assertFalse(list(self.root.parent.glob('.voice-import-*')))

    def test_version_export_boundary(self):
        key, a, b = [library.uid() for _ in range(3)]
        folder = self.root/key
        info = dict(id=key, schema=2, current=b, name='../a/"\\\n汉字', versions=[
            dict(id=a,number=1), dict(id=b,number=2)])
        library.write(folder/'info.json', info)
        for v in [a,b]:
            path = folder/'versions'/v/'voice.safetensors'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'local')
        for version, n in [('',2),(a,1),(b,2)]:
            path, name = portable.get_export(key, version)
            self.assertEqual(path.parent.name, version or b)
            self.assertNotRegex(name, r'[/\\\n"]')
            self.assertTrue(name.endswith(f'-V{n}.safetensors'))
        for bad in ('../', 'a'*33, 'G'*32, None):
            with self.assertRaises(ValueError):
                portable.get_export(bad)
            with self.assertRaises(ValueError):
                portable.get_export(key, bad)
        with self.assertRaises(FileNotFoundError):
            portable.get_export(key, library.uid())
        hidden = folder/'versions'/b/'voice.safetensors'
        hidden.unlink()
        hidden.symlink_to(folder/'info.json')
        with self.assertRaises(FileNotFoundError):
            portable.get_export(key)
        library.write(folder/'info.json', dict(info, id=a))
        with self.assertRaises(ValueError):
            portable.get_export(key, a)
