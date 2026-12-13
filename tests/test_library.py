from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import studio


class LibraryStatusTest(unittest.TestCase):
    def test_missing_logs_do_not_block_library(self):
        with tempfile.TemporaryDirectory() as root:
            logs = Path(root)
            with patch.multiple(studio, current='0'*32, child=None, JOBS=logs):
                self.assertIsNone(studio.state()['job'])
                job = logs / studio.current
                studio.write(job / 'request.json', {'mode':'mix'})
                self.assertEqual(studio.state()['job']['state'], 'error')
                studio.write(job / 'result.json', {'ok':True})
                self.assertEqual(studio.state()['job']['state'], 'done')
                (job / 'request.json').write_text('{', encoding='utf-8')
                self.assertIsNone(studio.job_state())

    def test_path_and_limit_validation(self):
        for key, value in [('project','..'), ('voice','D:/models'), ('take','../music'),
                           ('format','txt'), ('reverb',300), ('delay_ms',-99999)]:
            with self.assertRaises(studio.ValidationError):
                studio.Settings(mode='cover', **{key:value})
