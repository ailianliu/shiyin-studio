"""One-song-at-a-time imports. Only synthetic audio and temporary voice banks."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from library import read, uid
import profiles
import studio


class GuidedTakeTest(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(profiles,'VOICES',self.temp/'voices'))
        self.enterContext(patch.multiple(studio,VOICES=profiles.VOICES,JOBS=self.temp/'jobs',
                                         PROJECTS=self.temp/'projects',child=None,current=None,
                                         refining_preview=False))
        self.bank = profiles.new_profile('测试声音')
        self.root = profiles.VOICES/self.bank['id']
        self.base = uid()
        self.bank['versions'].append(dict(id=self.base,number=3,total_epochs=30,duration=20,sample_ids=[]))
        self.bank['current'] = self.base
        profiles.save(self.bank)
        self.task = 'focus1-'+self.base+'-'
        self.opts = dict(mode='ingest',profile=self.bank['id'],base=self.base)

    def wave(self, hz):
        path = self.temp/f'{hz}.wav'
        t = np.arange(profiles.RATE*3)/profiles.RATE
        sf.write(path,.2*np.sin(2*np.pi*(hz+t**2)*t) if hz else np.zeros_like(t),profiles.RATE)
        return path

    def test_mixed_import_with_matching_names_and_rejections(self):
        a,b,silent = self.wave(210),self.wave(410),self.wave(0)
        files = [a,a,silent,b]
        first,last = self.task+'friends',self.task+'sailor'
        req = studio.Settings(**self.opts,guide_steps=['melody','variety','free','variety'],
                              guide_tasks=[first,self.task+'ocean','',last])
        uploads = [SimpleNamespace(filename='同名.wav',size=x.stat().st_size,
                                   file=BytesIO(x.read_bytes())) for x in files]
        with patch.object(studio.subprocess,'Popen'), patch.object(studio.threading.Thread,'start'):
            job = studio.start(req,uploads)
        folder = studio.JOBS/job['id']
        work = folder/'work'
        opts = read(folder/'request.json')
        result = profiles.process(opts,sorted(work.glob('input*')),work,job['id'],lambda *_:None)
        self.assertEqual(result['added'],2)
        saved = read(self.root/'info.json')
        view = profiles.view(saved)
        self.assertEqual([(s['guide_step'],s['guide_task']) for s in view['samples']],
                         [('melody',first),('variety',last)])
        report = view['last_import']
        self.assertGreater(view['focus_pitch']['upper'], 2)
        self.assertGreater(view['focus_pitch']['voiced'], 5)
        self.assertEqual(report['job_id'],job['id'])
        ids = [s['id'] for s in view['samples']]
        self.assertEqual(report['sample_ids'],[ids[0],'','',ids[1]])
        self.assertEqual([s['index'] for s in report['skipped']],[1,2])
        profiles.include(saved,ids[0],False)
        profiles.label(saved,ids[1],'melody')
        rows = profiles.view(read(self.root/'info.json'))['samples']
        self.assertEqual([r['guide_task'] for r in rows if r['enabled']],[last])
        self.assertEqual(rows[0]['guide_task'],first)

    def test_settings_validate_task_names_and_file_count(self):
        valid = ['']+[self.task+s for s in ('friends','deskmate','kiss','heroes','childhood',
                                            'ocean','sailor','moon','soft','vowels')]
        self.assertEqual(studio.Settings(**self.opts,guide_tasks=valid).guide_tasks,valid)
        for task in [None,False,1,'bad','focus1-short-moon',self.task+'other',self.task+'../friends']:
            with self.assertRaises(studio.ValidationError):
                studio.Settings(**self.opts,guide_tasks=[task])
            with self.assertRaises(ValueError):
                profiles.task_labels(self.bank,[task],1)
        for tasks in ([],[self.task+'soft','']):
            with self.assertRaises(studio.HTTPException) as err:
                studio.start(studio.Settings(**self.opts,guide_tasks=tasks),[object()])
            self.assertEqual(err.exception.status_code,400)

    def test_reject_wrong_bank_version_or_mode_before_upload(self):
        settings = dict(self.opts,guide_tasks=[self.task+'moon'])
        for change in [dict(profile='',name='新建'),dict(mode='cover'),dict(base=uid()),
                       dict(guide_tasks=['focus1-'+uid()+'-moon'])]:
            with self.assertRaises(studio.HTTPException) as err:
                studio.start(studio.Settings(**{**settings,**change}),[object()])
            self.assertIn(err.exception.status_code,(400,409))
        self.assertFalse(studio.JOBS.exists())

    def test_worker_rechecks_version_before_import(self):
        before = (self.root/'info.json').read_bytes()
        for change in [dict(base=uid()),dict(guide_tasks=['focus1-'+uid()+'-kiss']),
                       dict(guide_tasks=[])]:
            opts = {**self.opts,'guide_tasks':[self.task+'kiss'],**change}
            with self.assertRaises(ValueError):
                profiles.process(opts,[self.temp/'missing.wav'],self.temp,uid(),lambda *_:None)
        self.assertEqual((self.root/'info.json').read_bytes(),before)

    def test_train_and_legacy_imports(self):
        opts = dict(self.opts,mode='train',guide_tasks=[self.task+'heroes',''],
                    guide_steps=['variety','free'])
        with patch.object(profiles,'train_version',return_value=dict(number=4,score=None)) as train:
            profiles.process(opts,[self.wave(220),self.wave(420)],self.temp,uid(),lambda *_:None)
        saved = train.call_args.args[0]
        self.assertEqual([s['guide_task'] for s in saved['samples']],[self.task+'heroes',''])
        del saved['samples'][0]['guide_task']
        self.assertEqual(profiles.view(saved)['samples'][0]['guide_task'],'')
        self.assertEqual(profiles.task_labels(self.bank,None,2),['',''])
