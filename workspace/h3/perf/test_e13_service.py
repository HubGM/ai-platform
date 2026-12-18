"""Controller checks, independent of the four-GPU deployment."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import e13_service as service


class ServiceTests(unittest.TestCase):
    def test_workload_and_private_holdout(self):
        rows = service.plan(5)
        self.assertEqual(len(rows),24)
        self.assertEqual(sum(r['warmup'] for r in rows),4)
        self.assertEqual(len({r['name'] for r in rows}),24)
        for i in range(6):
            self.assertEqual({r['case'] for r in rows if r['cycle']==i},set(service.CASES))
        with patch.object(service.e11_cache,'load',side_effect=lambda *a:dict.fromkeys([19904,12128,8992,7840])):
            self.assertNotIn(7840,service.snapshot('k',True))
            self.assertIn(7840,service.snapshot('k',False))
        with patch.object(service.e11_cache,'load',return_value={}):
            self.assertEqual(service.snapshot('k',False),{})
            with self.assertRaises(ValueError):
                service.snapshot('k',True)

    def test_key_lifetime(self):
        with TemporaryDirectory() as d, patch.object(service.run,'note'):
            folder=Path(d)/'A-service'
            folder.mkdir()
            key=folder/'api.key'
            server,session=Mock(),Mock()
            session.headers={'Authorization':'Bearer dummy'}
            def poll():
                self.assertEqual(key.stat().st_mode & 0o777,0o600)
                self.assertEqual(key.read_text(),'dummy')
                return 1
            server.poll.side_effect=poll
            with self.assertRaises(ValueError):
                service.serve(folder,session,'localhost',{},server)
            self.assertFalse(key.exists())

    def test_cancel_probe_rejects_non_job_ids(self):
        with TemporaryDirectory() as d:
            folder=Path(d)
            (folder/'server.log').touch()
            session=Mock()
            session.post.return_value.json.return_value={'id':'../other'}
            with self.assertRaises(ValueError):
                service.cancel_probe(folder,session,'localhost',{},b'')
            session.delete.assert_not_called()
