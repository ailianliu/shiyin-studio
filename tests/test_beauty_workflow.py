"""Offline integration tests. Only synthetic stems, no live server or neural models."""

from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from mixing import mix, polish


CODE = Path(__file__).resolve().parents[1]


def synthetic(rate, seconds, intro=0, hz=220):
    t = np.arange(round(rate * seconds)) / rate
    phase = 2*np.pi*hz*t + .7*np.sin(2*np.pi*3.1*t)
    y = .14*np.sin(phase) + .065*np.sin(phase*2) + .038*np.sin(phase*13)
    y *= .7+.29*np.sin(2*np.pi*.41*t)
    if intro:
        y[t < intro] = 0
        y[rate//2] = .7  # One isolated click must not count as the vocal onset.
    return y.astype("float32")


def upload(filename, y):
    stream = BytesIO()
    sf.write(stream, y, 44100, format="WAV", subtype="FLOAT")
    stream.seek(0)
    return SimpleNamespace(file=stream, filename=filename, size=stream.getbuffer().nbytes)


class BeautyWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory(prefix="模拟工作台 ")))
        # library.py initializes data directories at import time. Load a private
        # copy so even that initialization cannot touch a user's actual library.
        (self.tmp / "web").mkdir()
        shutil.copyfile(CODE/"library.py", self.tmp/"library.py")
        self.library = self._load("library", self.tmp/"library.py")
        self.profiles = self._load("profiles", CODE/"profiles.py")
        with patch.object(subprocess, "check_output", return_value=b"test CPU"):
            self.studio = self._load("studio", CODE/"studio.py")
        self.assertEqual(self.studio.ROOT, self.tmp.resolve())
        self.assertEqual(self.profiles.VOICES, self.tmp.resolve()/"data"/"voices")
        self.enterContext(patch.dict(os.environ, {}))
        self.convert = Mock(side_effect=self._convert)
        self._bind("voice", SimpleNamespace(convert=self.convert))

    def _bind(self, name, module):
        if name in sys.modules:
            self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
        else:
            self.addCleanup(sys.modules.pop, name, None)
        sys.modules[name] = module

    def _load(self, name, path):
        spec = spec_from_file_location(name, path)
        module = module_from_spec(spec)
        self._bind(name, module)
        spec.loader.exec_module(module)
        return module

    def _convert(self, source, model, output, octave, blend, progress, *, guard=False):
        self.assertEqual(model, self.fake_model)
        self.assertEqual((source.name, octave, blend), ("vocals.wav", -1, .32))
        self.assertEqual(sf.info(source).samplerate, 44100)
        self.assertTrue(output.is_relative_to(self.library.JOBS))
        sf.write(output, self.dry, 40000, subtype="FLOAT")
        progress(1., "已生成合成测试人声")

    def _job(self, files=(), **options):
        """Run studio.start and its real worker synchronously in this process."""
        s, lib = self.studio, self.library
        child = Mock()
        child.poll.return_value = None
        with patch.object(subprocess, "Popen", return_value=child) as spawn, \
                patch.object(s.threading.Thread, "start"):
            status = s.start(s.Settings(**options), files)
        self.assertEqual(status["state"], "running")
        job_id = status["id"]
        self.assertEqual(spawn.call_args.args[0][-1], job_id)
        with patch.object(sys, "argv", ["worker.py", job_id]):
            runpy.run_path(str(CODE/"worker.py"), run_name="__main__")
        child.poll.return_value = 0
        result = s.job_state()
        self.assertEqual(result["state"], "done")
        self.assertTrue(result["ok"])
        self.assertEqual(result["percent"], 100)
        project = lib.PROJECTS/result["project"]
        version = lib.read(project/"info.json")["versions"][0]
        self.assertEqual(version["id"], result["version"])
        self.assertTrue((project/version["file"]).is_file())
        return project, version

    def test_duet_cover_then_remix_preview_and_download(self):
        import duet
        s, lib = self.studio, self.library
        profile = self.profiles.new_profile("对唱测试")
        profile.update(current=lib.uid())
        profile["versions"].append(dict(number=1, id=profile["current"]))
        lib.write(lib.VOICES/profile["id"]/"info.json", profile)
        model = self.profiles.model_path(profile)
        model.parent.mkdir(parents=True)
        model.touch()

        def stereo(hz):
            x = synthetic(44100, 3, hz=hz)
            return np.column_stack([x,x*.8])

        male, female = stereo(186), stereo(325)
        inputs = [upload("人声.wav", male+female), upload("伴奏.wav", stereo(120))]
        def split(source, a, b, progress):
            self.assertEqual(source.name, 'vocals.wav')
            sf.write(a, male, 44100, subtype='FLOAT')
            sf.write(b, female, 44100, subtype='FLOAT')

        def convert(source, path, target, octave, blend, progress, *, guard=False):
            self.assertTrue(guard)
            self.assertEqual(path, model)
            np.testing.assert_array_equal(sf.read(source)[0], male)
            sf.write(target, synthetic(40000, 3), 40000)
            return [1.23]

        def refine(dry, reference, result, settings, origin, progress):
            self.assertEqual(origin['duet'], 'male')
            np.testing.assert_array_equal(sf.read(reference)[0], male)
            shutil.copyfile(dry, result)
            return {}

        self.convert.side_effect = convert
        self._bind('refinement',SimpleNamespace(render=Mock(side_effect=refine)))
        with patch.object(duet,'ready',return_value=True), patch.object(duet,'separate',side_effect=split) as sep:
            self.assertTrue(s.state()['duet']['ready'])
            project, v = self._job(inputs, mode='cover', source='tracks', voice=profile['id'],
                                   duet='male', refine={'preset':'studio'})
        sep.assert_called_once()
        self.assertEqual(v['duet'], 'male')
        self.assertEqual(v['melody_repairs'],[1.23])
        a, b = duet.paths(project,v['take'])
        for saved, expected in [(a,male), (b,female)]:
            self.assertEqual(s.audio(project.name, saved.name).path,saved)
            np.testing.assert_array_equal(sf.read(saved)[0],expected)
        bad = project/f"female-{lib.uid()}.wav"
        bad.touch()
        for name in (bad.name, 'male-vocals.wav', '../'+a.name, b.name+'.mp3'):
            with self.assertRaises(s.HTTPException) as err:
                s.audio(project.name,name)
            self.assertEqual(err.exception.status_code,404)

        with patch.object(duet,'ready',return_value=False):
            _, remix = self._job(mode='mix', project=project.name, take=v['take'],
                                 refine={'preset':'studio'}, reverb=0)
        self.convert.assert_called_once()
        self.assertEqual((remix['take'],remix['duet']),(v['take'],'male'))
        self.assertEqual(remix['melody_repairs'],[1.23])
        expected = self.tmp/'expected.wav'
        mix(project/remix['refined'],project/'music.wav',expected,partner=b,reverb=0,focus=58)
        self.assertEqual(expected.read_bytes(),(project/remix['file']).read_bytes())
        with patch('audition.render_pair',return_value=(b'1',b'2',0.)) as preview:
            s.audition(s.Audition(project=project.name,take=v['take'],compare='mix',
                                   refine={'preset':'studio'}))
        self.assertEqual(preview.call_args.kwargs['reference'],a)
        self.assertEqual(preview.call_args.kwargs['partner'],b)
        _, all_voices = self._job(mode='mix',project=project.name,take='vocals',reverb=0)
        self.assertNotIn('duet',all_voices)
        mix(project/'vocals.wav',project/'music.wav',expected,reverb=0)
        self.assertEqual(expected.read_bytes(),(project/all_voices['file']).read_bytes())

    def test_auto_key_and_manual_duet_reuse_exact_take(self):
        s, lib = self.studio, self.library
        profile = self.profiles.new_profile("自动选调测试")
        row = dict(id=lib.uid(), guide_step='melody', pitches=[0.]*128)
        row['pitches'][55] = 15.
        profile.update(current=lib.uid(),samples=[row])
        profile['versions'].append(dict(number=1, id=profile['current'],sample_ids=[row['id']]))
        lib.write(lib.VOICES/profile["id"]/"info.json",profile)
        model = self.profiles.model_path(profile)
        model.parent.mkdir(parents=True)
        model.touch()
        def stereo(hz):
            x = synthetic(44100,2,hz=hz)
            return np.column_stack([x,.85*x])
        def convert(source,model,output,octave,blend,progress, *, guard=False):
            sf.write(output,synthetic(40000,2,hz=225),40000)
        def transpose(source,output,shift,*,vocal=False):
            self.assertEqual(source.name.startswith('female-'),vocal)
            sf.write(output,stereo(303 if vocal else 165),44100,subtype='FLOAT')
        def split(source,a,b,progress):
            sf.write(a,stereo(165),44100,subtype='FLOAT')
            sf.write(b,stereo(262),44100,subtype='FLOAT')
        self.convert.side_effect = convert
        inputs=[upload("领唱.wav",stereo(262)),upload("乐器.wav",stereo(132))]
        with patch('keyfit.recommend',return_value=-5) as recommend, patch('transpose.shift_track',side_effect=transpose) as move:
            project,v=self._job(inputs,mode='cover',source='tracks',key_mode='auto',voice=profile['id'])
            recommend.assert_called_once()
            self.assertFalse(self.convert.call_args.kwargs['guard'])
            self.assertEqual(self.convert.call_args.args[3],-5/12)
            self.assertEqual(v['semitones'],-5)
            self.assertEqual(move.call_count,1)
            self.assertEqual(move.call_args.args[2],-5)
            self.assertEqual(move.call_args.args[0],project/'music.wav')
            with patch('duet.ready',return_value=True),patch('duet.separate',side_effect=split):
                _,duet=self._job(mode='cover',project=project.name,voice=profile['id'],
                                 key_mode='manual',semitones=3,duet='male')
            self.assertEqual(self.convert.call_args.args[3],3/12)
            self.assertEqual([c.args[2] for c in move.call_args_list],[-5,3,3])
            for saved in [v,duet]:
                take=saved['take']
                backing=project/f'music-{take}.wav'
                partner=project/f'partner-{take}.wav'
                self.assertEqual(s.audio(project.name,backing.name).path,backing)
                if saved is duet:
                    self.assertEqual(s.audio(project.name,partner.name).path,partner)
                else:
                    partner.touch()
                    with self.assertRaises(s.HTTPException):
                        s.audio(project.name,partner.name)
                _,remix=self._job(mode='mix',project=project.name,take=take,octave=1,reverb=0)
                self.assertEqual(remix['semitones'],saved['semitones'])
                self.assertEqual(remix['key_mode'],saved['key_mode'])
                self.assertEqual(remix['octave'],0)
                output=self.tmp/'对照.wav'
                mix(project/(take+'.wav'),backing,output,reverb=0,partner=partner if saved is duet else None)
                self.assertEqual(output.read_bytes(),(project/remix['file']).read_bytes())
                with patch('audition.render_pair',return_value=(b'a',b'b',0)) as preview:
                    s.audition(s.Audition(project=project.name,take=take,compare='mix',refine={'preset':'studio'}))
                kwargs=preview.call_args.kwargs
                self.assertEqual(kwargs['backing'],backing)
                self.assertEqual(kwargs['origin']['semitones'],saved['semitones'])
                if saved is duet:
                    self.assertEqual(kwargs['partner'],partner)
            self.assertEqual(move.call_count,3)
            self.assertEqual(self.convert.call_count,2)
            recommend.assert_called_once()

    def test_no_ambiguous_or_unbounded_transposition(self):
        s=self.studio
        for key in [12,-12,False,.5,'3']:
            with self.assertRaises(s.ValidationError):
                s.Settings(mode='cover',key_mode='manual',semitones=key)
        with patch.object(subprocess,'Popen') as spawn:
            for bad in [dict(mode='mix',key_mode='auto'),
                        dict(mode='cover',key_mode='auto',octave=-1),
                        dict(mode='cover',key_mode='auto',semitones=1),
                        dict(mode='train',key_mode='manual'),
                        dict(mode='cover',semitones=4)]:
                with self.assertRaises(s.HTTPException) as error:
                    s.start(s.Settings(**bad),[])
                self.assertIn('变调',error.exception.detail)
            spawn.assert_not_called()

    def test_invalid_duet_requests_fail_before_creating_a_job(self):
        s = self.studio
        with self.assertRaises(s.ValidationError):
            s.Settings(mode='cover',duet='other')
        with patch('duet.ready',return_value=False), patch.object(subprocess,'Popen') as spawn:
            self.assertFalse(s.state()['duet']['ready'])
            for mode in ('split','mix','train','cover'):
                with self.assertRaises(s.HTTPException) as err:
                    s.start(s.Settings(mode=mode,duet='male'),[])
                self.assertIn('男声' if mode!='cover' else 'setup_duet',err.exception.detail)
            spawn.assert_not_called()

    def test_cover_remix_new_preset_and_bypass(self):
        lib, s = self.library, self.studio
        profile = self.profiles.new_profile("测试音色")
        profile.update(current=lib.uid())
        profile["versions"].append(dict(number=3, id=profile["current"]))
        lib.write(lib.VOICES/profile["id"]/"info.json", profile)
        self.fake_model = self.profiles.model_path(profile)
        self.fake_model.parent.mkdir(parents=True)
        self.fake_model.touch()
        self.dry = synthetic(40000, 2.6)
        tracks = [upload("合成.wav", synthetic(44100, 2.6, hz=330)),
                  upload("伴奏.wav", synthetic(44100, 2.6, hz=155))]
        project, cover = self._job(tracks, mode="cover", source="tracks", voice=profile["id"],
                                   octave=-1, blend=.32, beauty="warm", beauty_amount=78,
                                   reverb=29, delay_ms=82, music_db=-4, vocal_db=2)
        self.assertEqual(cover["id"], cover["take"])
        self.assertEqual((cover["mode"], cover["name"]), ("cover", "测试音色 · V3"))
        self.assertEqual((cover["beauty"], cover["beauty_amount"]), ("warm", 78))
        self.assertEqual(cover["polished"], f"polished-{cover['id']}.wav")
        self.assertEqual([cover[k] for k in ("reverb", "delay_ms", "music_db", "vocal_db")],
                         [29, 82, -4, 2])
        dry = project/(cover["take"]+".wav")
        self.assertEqual((sf.info(dry).samplerate, sf.info(dry).channels), (40000, 1))
        np.testing.assert_array_equal(sf.read(dry, dtype="float32")[0], self.dry)
        original = {p.name: p.read_bytes() for p in project.glob("*.wav")}
        expected = self.tmp/"参考.wav"
        polish(dry, expected, "warm", 78)
        self.assertEqual(expected.read_bytes(), original[cover["polished"]])
        # Deliberately conflicting UI controls must not change take provenance.
        params = dict(mode="mix", project=project.name, take=cover["take"],
                      voice=lib.uid(), octave=1, blend=.8, reverb=0)
        _, bright = self._job(**params, beauty="bright", beauty_amount=61)
        for field in ("take", "name", "voice", "octave", "blend"):
            self.assertEqual(bright[field], cover[field])
        self.assertEqual(bright["mode"], "mix")
        self.assertNotEqual(bright["polished"], cover["polished"])
        polish(dry, expected, "bright", 61)
        self.assertEqual((project/bright["polished"]).read_bytes(), expected.read_bytes())
        self.assertNotEqual(expected.read_bytes(), original[cover["polished"]])
        mix(dry, project/"music.wav", expected, reverb=0, beauty="bright", beauty_amount=61)
        self.assertEqual((project/bright["file"]).read_bytes(), expected.read_bytes())
        mix(dry, project/"music.wav", expected, reverb=0)
        for mode, amount in (("off", 45), ("natural", 0)):
            _, off = self._job(**params, beauty=mode, beauty_amount=amount)
            self.assertIsNone(off["polished"])
            self.assertFalse((project/f"polished-{off['id']}.wav").exists())
            self.assertEqual((project/off["file"]).read_bytes(), expected.read_bytes())
        self.convert.assert_called_once()
        for filename, payload in original.items():
            self.assertEqual((project/filename).read_bytes(), payload)
        versions = lib.read(project/"info.json")["versions"]
        self.assertEqual([v["beauty"] for v in versions], ["natural", "off", "bright", "warm"])
        for v in (bright, cover):
            response = s.audio(project.name, v["polished"])
            self.assertEqual(response.media_type, "audio/wav")
            self.assertEqual(Path(response.path), project/v["polished"])

    def test_classic_refinement_is_independent_and_reversible(self):
        lib,s = self.library,self.studio
        profile = self.profiles.new_profile('本地测试')
        profile.update(current=lib.uid())
        profile['versions'].append(dict(number=3,id=profile['current']))
        lib.write(lib.VOICES/profile['id']/'info.json',profile)
        self.fake_model = self.profiles.model_path(profile)
        self.fake_model.parent.mkdir(parents=True)
        self.fake_model.touch()
        self.dry = synthetic(40000,2.2)
        def adjust(dry,ref,out,settings,origin,progress):
            self.assertEqual(origin['voice_version'],profile['current'])
            self.assertEqual(origin['octave'],-1)
            np.testing.assert_array_equal(sf.read(dry,dtype='float32')[0],self.dry)
            self.assertEqual(ref.name,'vocals.wav')
            sf.write(out,self.dry*(.5 if settings['preset']=='studio' else .75),40000,subtype='PCM_24')
            return dict(tuned_seconds=1.1,breath_seconds=0.,repaired_count=0,rerendered_count=0)
        tracks = [upload('主唱.wav',synthetic(44100,2.2)),upload('伴奏.wav',synthetic(44100,2.2,hz=155))]
        with patch('refinement.render',side_effect=adjust) as refine:
            project,v1 = self._job(tracks,mode='cover',source='tracks',voice=profile['id'],
                                    octave=-1,blend=.32,refine=dict(preset='studio'),beauty='bright')
            source = project/v1['refined']
            self.assertEqual(s.audio(project.name,v1['refined']).path,source)
            old = {wav:wav.read_bytes() for wav in project.glob('*.wav')}
            polish(source,self.tmp/'compare.wav','bright',45)
            self.assertEqual((self.tmp/'compare.wav').read_bytes(),old[project/v1['polished']])
            params = dict(mode='mix',project=project.name,take=v1['take'],octave=1,voice=lib.uid())
            _,v2 = self._job(**params,refine=dict(preset='strong',level=67))
            self.assertNotEqual(v2['refined'],v1['refined'])
            self.assertEqual(v2['refine']['tune'],78)
            self.assertEqual(v2['refine']['level'],67)
            self.assertEqual(v2['refine_report']['tuned_seconds'],1.1)
            _,v3 = self._job(**params)
            self.assertIsNone(v3['refined'])
            self.assertEqual(v3['take'],v1['take'])
            self.assertEqual(refine.call_count,2)
            self.convert.assert_called_once()
            for path,contents in old.items():
                self.assertEqual(path.read_bytes(),contents)

    def test_refinement_rejects_wrong_engine_or_take_and_bad_controls(self):
        lib,s = self.library,self.studio
        folder,take = self._audition_project()
        req = dict(project=folder.name,refine=dict(preset='natural'))
        lib.write(folder/'info.json',dict(versions=[dict(take=take,engine='soulx')]))
        for key in ('vocals',take):
            with self.assertRaises(s.HTTPException):
                s.start(s.Settings(**req,mode='mix',take=key),[])
            with self.assertRaises(s.HTTPException):
                s.audition(s.Audition(**req,take=key))
            self.assertFalse(s.refining_preview)
        invalid = 'refined-'+take+'.wav'
        (folder/invalid).touch()
        with self.assertRaises(s.HTTPException):
            s.audio(folder.name,invalid)
        for config in [dict(tune=101),dict(tone=101),dict(breath=-1),dict(vibrato=True),dict(preset='x'),dict(repair=2)]:
            with self.assertRaises(s.ValidationError):
                s.Refinement(**config)

    def test_old_take_can_still_be_remixed_but_not_regenerated(self):
        lib,s = self.library,self.studio
        folder,take = self._audition_project()
        sf.write(folder/'music.wav',synthetic(44100,2.5,hz=147),44100)
        source = dict(take=take,engine='soulx',name='旧歌声',voice=lib.uid(),octave=0,blend=.45)
        lib.write(folder/'info.json',dict(id=folder.name,versions=[source]))
        original = (folder/(take+'.wav')).read_bytes()
        with self.assertRaises(s.ValidationError):
            s.Settings(mode='cover',engine='soulx')
        with self.assertRaises(s.ValidationError):
            s.Settings(mode='soul_preview')
        _,remix = self._job(mode='mix',project=folder.name,take=take)
        self.assertEqual(remix['engine'],source['engine'])
        self.assertEqual(remix['take'],take)
        self.assertEqual((folder/(take+'.wav')).read_bytes(),original)
        self.assertEqual(s.audio(folder.name,take+'.wav').media_type,'audio/wav')
        self.convert.assert_not_called()

    def test_both_auditions_share_one_render_and_keep_mixer_settings(self):
        s = self.studio
        folder,take = self._audition_project()
        sf.write(folder/'music.wav',synthetic(44100,22,hz=1234),44100)
        req = s.Audition(project=folder.name,take=take,position=5.233,compare='mix',both=True,
                         refine=dict(preset='studio'),beauty='warm',reverb=17,delay_ms=-83,music_db=-3)
        with patch('audition._preview_refine',side_effect=lambda path,src,x,*args:x*.65) as process, \
                patch('audition.mix',wraps=mix) as blend:
            result = s.audition(req)
        process.assert_called_once()
        self.assertEqual([a.kwargs['focus'] for a in blend.call_args_list],[0,58])
        for call in blend.call_args_list:
            self.assertEqual([call.kwargs[k] for k in ('beauty','reverb','delay_ms','music_db')],
                             ['warm',17,-83,-3])
        self.assertEqual(float(result.headers['X-Start-Seconds']),5.233)
        a,b,c = (int(result.headers[k]) for k in ('X-Before-Bytes','X-Pair-Bytes','X-Other-Before-Bytes'))
        offsets = [0,a,b,b+c,len(result.body)]
        data = [sf.read(BytesIO(result.body[first:last]))[0] for first,last in zip(offsets,offsets[1:])]
        self.assertTrue(all(x.shape==(12*44100,2) for x in data))
        np.testing.assert_allclose(data[2],data[3],atol=1e-6)
        self.assertGreater(np.std(data[1]-data[0]),.0001)
        self.assertGreater(np.std(data[2]-data[0]),.02)
        self.assertFalse(s.refining_preview)

    def _audition_project(self):
        lib = self.library
        project, take = lib.PROJECTS/lib.uid(), lib.uid()
        lib.write(project/"info.json", dict(id=project.name, versions=[dict(take=take)]))
        raw = synthetic(44100, 22, intro=4, hz=330)
        sf.write(project/"vocals.wav", np.stack((raw, .65*raw), axis=1), 44100, subtype="FLOAT")
        sf.write(project/(take+".wav"), synthetic(40000, 22, intro=4), 40000, subtype="FLOAT")
        return project, take

    def test_audition_intro_position_and_end(self):
        project, take = self._audition_project()
        original = {p.name: p.read_bytes() for p in project.iterdir()}
        s = self.studio
        for key, position, expected in (("vocals", 0, 3.7), (take, 0, 3.7),
                                        (take, 6.25, 6.25), ("vocals", 21, 10)):
            with self.subTest(take=key, position=position):
                response = s.audition(s.Audition(project=project.name, take=key,
                                                beauty="natural", position=position))
                self.assertEqual(response.media_type, "application/octet-stream")
                self.assertAlmostEqual(float(response.headers["X-Start-Seconds"]), expected)
                split = int(response.headers["X-Before-Bytes"])
                before, rate = sf.read(BytesIO(response.body[:split]))
                after, other_rate = sf.read(BytesIO(response.body[split:]))
                self.assertEqual((rate, other_rate), (44100, 44100))
                self.assertEqual(before.shape, (12*rate, 2))
                self.assertEqual(before.shape, after.shape)
                self.assertGreater(np.std(after-before), .0005)
                self.assertTrue(np.isfinite(after).all())
                self.assertEqual(np.max(np.abs(before[[0, -1]])), 0)
                if not position:
                    self.assertLess(np.abs(before[:int(.28*rate)]).max(), 1e-5)
                    self.assertGreater(np.std(before[int(.33*rate):rate]), .02)
                if key == "vocals":
                    start = round(expected*rate)
                    dry = sf.read(project/"vocals.wav", start=start, frames=len(before))[0]
                    np.testing.assert_allclose(before[500:-500], .94*dry[500:-500], atol=3e-7)
                else:
                    np.testing.assert_array_equal(before[:, 0], before[:, 1])
        self.assertEqual({p.name: p.read_bytes() for p in project.iterdir()}, original)

    def test_reject_unlisted_takes_and_polished_routes(self):
        s, lib = self.studio, self.library
        project, _ = self._audition_project()
        invalid = lib.uid()
        (project/(invalid+".wav")).touch()
        unlisted = f"polished-{invalid}.wav"
        (project/unlisted).touch()
        for filename in (unlisted, "../"+unlisted, "polished-vocals.wav"):
            with self.assertRaises(s.HTTPException) as exc:
                s.audio(project.name, filename)
            self.assertEqual(exc.exception.status_code, 404)
        with self.assertRaises(s.ValidationError):
            s.Audition(project=project.name, take="../vocals", beauty="warm")
        with self.assertRaises(s.HTTPException) as exc:
            s.audition(s.Audition(project=project.name, take=invalid, beauty="warm"))
        self.assertEqual(exc.exception.status_code, 404)
        self.assertFalse(s.preview_lock.locked())
        with patch.object(subprocess, "Popen") as spawn:
            with self.assertRaises(s.HTTPException) as exc:
                s.start(s.Settings(mode="mix", project=project.name, take=invalid), [])
            self.assertEqual(exc.exception.status_code, 400)
            spawn.assert_not_called()
        for mode, amount in (("off", 45), ("warm", 0)):
            with self.assertRaises(s.HTTPException) as exc:
                s.audition(s.Audition(project=project.name, beauty=mode, beauty_amount=amount))
            self.assertEqual(exc.exception.status_code, 400)
