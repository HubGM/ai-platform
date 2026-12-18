"""Checks that E6 never silently changes a normal launch or uses a stale import."""
from contextlib import redirect_stderr
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import qk_overlay as overlay
import rank_check
import run


class OverlayTests(unittest.TestCase):
    def test_explicit_two_rank_sp(self):
        devices = ['3,GPU-a,41:00.0','4,GPU-b,42:00.0']
        pids = ['GPU-a,15','GPU-b,16']
        lines = []
        for n in range(2):
            lines += [f'(DiffusionWorker pid={n+15}) SP group details for rank {n}: '
                      f'sp_group=[0, 1], ulysses_group=[0, 1], ring_group=[{n}]',
                      f'(DiffusionWorker_SP{n} pid={n+15}) Worker {n}: Initialization complete.']
        pair = rank_check.verify_ranks(lines,devices,pids,'3,4',tp_size=1)
        self.assertEqual(pair['sp_groups'],[[3,4]])
        self.assertEqual(pair['tp_groups'],[[3],[4]])
        for order,tp in [('3,4',2),('4,3',1),('0,3,1,4',1),(None,1)]:
            with self.assertRaises(ValueError):
                rank_check.verify_ranks(lines,devices,pids,order,tp_size=tp)

    def test_research_only(self):
        with patch.dict(os.environ, H3_RESEARCH='0'), self.assertRaises(RuntimeError):
            overlay.require_research()
        for flags in [[],['--gpu-group','numa0'],['--gpu-group','numa1','--replay','elsewhere'],
                      ['--gpu-group','pair34','--precision','--replay','elsewhere']]:
            with (patch.object(sys,'argv',['run','--qk-study',*flags]),
                  patch.object(run.os,'umask'),redirect_stderr(io.StringIO()),
                  self.assertRaises(SystemExit)):
                run.main()
        with self.assertRaisesRegex(ValueError,'E6 study'):
            run.run(None,'A-qk',[],False,False,group='numa0',precision=True,qk_study=True)
        with self.assertRaisesRegex(ValueError,'E6 study'):
            run.run(None,'A-qk',[],False,False,group='numa1',qk_study=True)

    @unittest.skipUnless(overlay.LIB.exists(),'requires the pinned local H3 sources')
    def test_overlay_pins_and_worker_receipts(self):
        source = overlay.files('A-default')
        candidate = overlay.files('A-qk')
        self.assertEqual(source['e6_pack.py'],candidate['e6_pack.py'])
        for name in ('ulysses.py','minimax_h3_blocks.py'):
            self.assertNotEqual(source[name],candidate[name])
        with patch.dict(overlay.PINS, {overlay.ULYSSES:'invalid'}), self.assertRaises(ValueError):
            overlay.files('A-qk')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/'A-qk'
            root.mkdir()
            private = root/'qk-overlay'
            env = {}
            with patch.object(overlay,'require_research'):
                overlay.configure(root,env)
            self.assertEqual(env['PYTHONPATH'],str(private))
            pids = [7,8,9,10]
            (root/'rank.json').write_text(json.dumps(dict(workers=[dict(pid=p) for p in pids])))
            for name in ('minimax_h3_blocks','ulysses'):
                digest = hashlib.sha256(candidate[name+'.py']).hexdigest()
                for p in pids:
                    (private/f'{name}.{p}.sha256').write_text(digest)
            self.assertEqual(len(overlay.verify(root)),64)
            (private/'ulysses.8.sha256').write_text('old')
            with self.assertRaisesRegex(ValueError,'receipt'):
                overlay.verify(root)
            (private/'e6_pack.py').write_text('stale')
            with self.assertRaisesRegex(ValueError,'overlay source'):
                overlay.verify(root)

    def test_unsupported_variants_and_source_drift(self):
        with self.assertRaises(ValueError):
            overlay.files('A-fp8')
        for source in ('absent','twice twice'):
            with self.assertRaises(ValueError):
                overlay.replace(source,'twice','replacement')
