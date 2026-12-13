"""SoulX workflow checks in a disposable library, with a synthetic model stand-in."""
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

from tests import test_beauty_workflow as fixtures


class SoulWorkflowTest(unittest.TestCase):
    _bind = fixtures.BeautyWorkflowTest._bind
    _load = fixtures.BeautyWorkflowTest._load

    def setUp(self):
        # Load library from the temporary tree before any of the application
        # modules import it. No requests, background server, GPU or real voices.
        self.tmp = Path(self.enterContext(TemporaryDirectory(prefix="模拟演绎 "))).resolve()
        (self.tmp/"web").mkdir()
        shutil.copyfile(fixtures.CODE/"library.py", self.tmp/"library.py")
        self.lib = self._load("library", self.tmp/"library.py")
        self.profiles = self._load("profiles", fixtures.CODE/"profiles.py")
        self.refs = self._load("soul_reference", fixtures.CODE/"soul_reference.py")
        self.engine = SimpleNamespace(ready=Mock(return_value=True), convert=Mock(side_effect=self._render))
        self._bind("soul_engine", self.engine)
        self.rvc = Mock(side_effect=AssertionError("RVC should not run in this workflow"))
        self._bind("voice", SimpleNamespace(convert=self.rvc))
        with patch.object(subprocess, "check_output", return_value=b"synthetic only"):
            self.s = self._load("studio", fixtures.CODE/"studio.py")
        self.enterContext(patch.dict(os.environ, {}))
        self.assertEqual(self.s.ROOT, self.tmp)
        self.assertEqual(self.refs.VOICES, self.tmp/"data"/"voices")
        profile = self.profiles.new_profile("未训练的合成参考")
        self.profile = profile
        self.voice = profile["id"]
        self.project = self.lib.PROJECTS/self.lib.uid()
        for i, step in enumerate(("melody", "free", "variety")):
            key = self.lib.uid()
            profile["samples"].append(dict(id=key, name=f"合成音 {i}", enabled=i != 2,
                                           guide_step=step, usable=8., voiced=8., duration=8.))
            folder = self.lib.VOICES/self.voice/"samples"/key
            folder.mkdir(parents=True)
            sf.write(folder/"clean.wav", fixtures.synthetic(40000, 8, hz=170+i*15), 40000)
        self.lib.write(self.lib.VOICES/self.voice/"info.json", profile)
        self.assertFalse(self.profiles.model_path(profile).exists())
        self.samples = self.refs.choices(profile)
        self.assertEqual([r["id"] for r in self.samples], [r["id"] for r in profile["samples"][:2]])

    def _project(self, seconds):
        self.lib.write(self.project/"info.json", dict(id=self.project.name, name="合成测试",
                       duration=seconds, updated=1, imported=True, versions=[]))
        for stem, hz in (("vocals", 260), ("music", 123)):
            audio = fixtures.synthetic(44100, seconds, hz=hz)
            sf.write(self.project/(stem+".wav"), np.column_stack((audio, audio)), 44100, subtype="FLOAT")

    def _render(self, source, output, info, opts, progress):
        self.assertTrue(Path(source).resolve().is_relative_to(self.tmp))
        self.assertTrue(Path(output).resolve().is_relative_to(self.tmp))
        self.assertEqual(info["id"], self.voice)
        self.assertFalse(info["versions"])
        self.rendered_input = sf.info(source).duration
        self.render_opts = opts.copy()
        samples = self.refs.choices(info)
        key = opts.get("reference") or samples[0]["id"]
        selection = next(row for row in samples if row["id"] == key)
        self.dry = fixtures.synthetic(40000, self.rendered_input, hz=213)
        sf.write(output, self.dry, 40000, subtype="FLOAT")
        progress(1., "测试演绎")
        return dict(id=key, name=selection["name"], start=0., seconds=8.)

    def _job(self, *, uploaded=None, **options):
        """Run the real submission and worker code, replacing only process launch."""
        child = Mock()
        child.poll.return_value = None
        with patch.object(subprocess, "Popen", return_value=child) as launch, \
                patch.object(self.s.threading.Thread, "start"):
            options.setdefault('project', self.project.name)
            job = self.s.start(self.s.Settings(**options), [] if uploaded is None else [uploaded])
        self.assertEqual(job["state"], "running")
        self.assertEqual(launch.call_args.args[0][-1], job["id"])
        folder = self.lib.JOBS/job["id"]
        with patch.object(sys, "argv", ["worker.py", job["id"]]):
            runpy.run_path(str(fixtures.CODE/"worker.py"), run_name="__main__")
        child.poll.return_value = 0
        result = self.lib.read(folder/"result.json")
        self.assertTrue(result["ok"])
        self.assertEqual(self.s.job_state()["state"], "done")
        self.rvc.assert_not_called()
        return folder, result

    def test_cover_without_training_and_remix_keep_selected_reference(self):
        self._project(3.5)
        state = self.s.state()
        self.assertTrue(state["soul"]["ready"])
        bank, = state["soul"]["voices"]
        self.assertEqual(bank["id"], self.voice)
        self.assertEqual(bank["samples"], self.samples)
        self.assertEqual([v["id"] for v in state["voices"]], [self.voice])
        _, result = self._job(mode="cover", engine="soulx", voice=self.voice, reference="",
                              performance="expressive", performance_amount=74, reverb=0)
        self.engine.convert.assert_called_once()
        self.assertEqual(self.rendered_input, 3.5)
        self.assertEqual(self.render_opts["performance"], "expressive")
        self.assertEqual(self.render_opts["performance_amount"], 74)
        cover = self.lib.read(self.project/"info.json")["versions"][0]
        self.assertEqual(result["version"], cover["id"])
        self.assertEqual(cover["take"], cover["id"])
        self.assertEqual(cover["mode"], "cover")
        expected = dict(engine="soulx", voice=self.voice, reference=self.samples[0]["id"],
                        reference_name=self.samples[0]["name"], performance="expressive",
                        performance_amount=74, reference_start=0., reference_seconds=8.)
        for name, value in expected.items():
            self.assertEqual(cover[name], value)
        dry = self.project/(cover["take"]+".wav")
        self.assertEqual((sf.info(dry).samplerate, sf.info(dry).channels), (40000, 1))
        np.testing.assert_array_equal(sf.read(dry, dtype="float32")[0], self.dry)
        self.assertAlmostEqual(sf.info(self.project/cover["file"]).duration, 3.5)
        # Deliberately change every setting in the form while remixing an old take.
        self._job(mode="mix", take=cover["take"], engine="rvc", voice=self.lib.uid(),
                  reference=self.samples[1]["id"], performance="steady", performance_amount=9,
                  beauty="warm", beauty_amount=60)
        remix, previous = self.lib.read(self.project/"info.json")["versions"]
        self.assertEqual(previous, cover)
        self.assertEqual(remix["mode"], "mix")
        self.assertNotEqual(remix["file"], cover["file"])
        for field in (*expected, "take", "name"):
            self.assertEqual(remix[field], cover[field])
        self.assertTrue((self.project/remix["polished"]).is_file())
        np.testing.assert_array_equal(sf.read(dry, dtype="float32")[0], self.dry)
        self.engine.convert.assert_called_once()

    def test_preview_is_positioned_and_does_not_change_project(self):
        self._project(21)
        original = {p.name: p.read_bytes() for p in self.project.iterdir()}
        selected = self.samples[1]
        folder, result = self._job(mode="soul_preview", engine="soulx", voice=self.voice,
                                   reference=selected["id"], performance="steady",
                                   performance_amount=36, position=4.25)
        self.engine.convert.assert_called_once()
        self.assertEqual(self.render_opts["reference"], selected["id"])
        self.assertEqual(self.render_opts["performance"], "steady")
        self.assertAlmostEqual(self.rendered_input, 12.)
        self.assertIs(result["preview"], True)
        self.assertAlmostEqual(result["start"], 4.25)
        self.assertAlmostEqual(result["seconds"], 12.)
        self.assertEqual(result["reference"], selected["id"])
        self.assertEqual(result["reference_name"], selected["name"])
        self.assertEqual({p.name: p.read_bytes() for p in self.project.iterdir()}, original)
        for name in ("vocals.wav", "music.wav"):
            selected_audio, _ = sf.read(self.project/name, start=round(4.25*44100), frames=12*44100)
            np.testing.assert_array_equal(sf.read(folder/"work"/name)[0], selected_audio)
        for name in ("vocal.wav", "mix.wav"):
            response = self.s.soul_preview(folder.name, name)
            self.assertEqual(response.media_type, "audio/wav")
            self.assertEqual(Path(response.path), folder/"preview"/name)
            self.assertAlmostEqual(sf.info(response.path).duration, 12., delta=.001)
        for name in ("request.json", "../result.json", "extra.wav"):
            with self.assertRaises(self.s.HTTPException) as error:
                self.s.soul_preview(folder.name, name)
            self.assertEqual(error.exception.status_code, 404)
        for status in (dict(ok=True, preview=False), dict(ok=False, preview=True), dict(ok=True)):
            self.lib.write(folder/"result.json", status)
            with self.assertRaises(self.s.HTTPException) as error:
                self.s.soul_preview(folder.name, "vocal.wav")
            self.assertEqual(error.exception.status_code, 404)

    def test_upload_preview_uses_short_window_without_creating_project(self):
        def separate(source, vocal, music, progress):
            self.assertAlmostEqual(sf.info(source).duration, 16.)
            shutil.copyfile(source, vocal)
            shutil.copyfile(source, music)
        self._bind("separation", SimpleNamespace(separate=separate))
        uploaded=fixtures.upload("预览.wav",fixtures.synthetic(44100,30))
        _, result=self._job(mode='soul_preview', engine='soulx', project='',
                            voice=self.voice,position=9.75,uploaded=uploaded)
        self.assertTrue(result['preview'])
        self.assertEqual(result['start'],9.75)
        self.assertEqual(result['seconds'],12.)
        self.assertFalse(list(self.lib.PROJECTS.iterdir()))

    def test_invalid_settings_and_missing_project_never_start(self):
        for kw in (dict(performance="unknown"), dict(performance_amount=-1),
                   dict(performance_amount=101), dict(reference="../fake"), dict(position=-1)):
            with self.assertRaises(self.s.ValidationError):
                self.s.Settings(mode="soul_preview", engine="soulx", **kw)
        with patch.object(subprocess, "Popen") as launch, patch.object(self.s.threading.Thread, "start"):
            for project in ("", self.lib.uid()):
                with self.assertRaises(self.s.HTTPException) as error:
                    self.s.start(self.s.Settings(mode="soul_preview", source="file",
                                 project=project, engine="soulx", voice=self.voice), [])
                self.assertEqual(error.exception.status_code, 400)
            launch.assert_not_called()
        self.engine.convert.assert_not_called()

    def test_reference_selection_and_unavailable_model(self):
        self._project(2)
        options = dict(mode="cover", engine="soulx", project=self.project.name, voice=self.voice)
        disabled = self.profile["samples"][-1]["id"]
        with patch.object(subprocess, "Popen") as launch, patch.object(self.s.threading.Thread, "start"):
            for reference in (disabled, self.lib.uid()):
                with self.assertRaises(self.s.HTTPException) as error:
                    self.s.start(self.s.Settings(**options, reference=reference), [])
                self.assertEqual(error.exception.status_code, 400)
            self.engine.ready.return_value = False
            self.assertFalse(self.s.state()["soul"]["ready"])
            with self.assertRaises(self.s.HTTPException) as error:
                self.s.start(self.s.Settings(**options), [])
            self.assertEqual(error.exception.status_code, 400)
            launch.assert_not_called()
        self.engine.convert.assert_not_called()
