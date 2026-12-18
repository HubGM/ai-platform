"""CPU checks for candidate isolation and two-pair aggregation."""
from contextlib import redirect_stderr
from io import StringIO
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import audit
import pair_screen as screen
import protocols
import run


class ScreenTest(unittest.TestCase):
    def test_profiles(self):
        self.assertEqual(protocols.PROFILES['default'],{})
        for name, change in protocols.PROFILES.items():
            self.assertEqual(len(change), int(name != 'default'))
            self.assertEqual(audit.expected_nccl(dict(policy='default',variant='A-'+name,
                                                      nccl_override=change)), change)
        with self.assertRaises(ValueError):
            audit.expected_nccl(dict(policy='default',variant='A-buf1',
                                     nccl_override={'NCCL_BUFFSIZE':'524288'}))
        self.assertEqual(audit.expected_nccl({'policy':'LOC'}),{'NCCL_P2P_LEVEL':'LOC'})

    def test_busy_gpu_stops_launch(self):
        cmd = ('numactl --cpunodebind=0 --membind=0 vllm serve model '
               '--omni --host 127.0.0.1 --port 8091')
        for profile in ('default','buf1'):
            with (tempfile.TemporaryDirectory() as tmp,
                  patch.object(run.socket,'socket',MagicMock()),
                  patch.object(run.subprocess,'check_output',return_value=cmd) as prepared,
                  patch.object(run.subprocess,'run',side_effect=RuntimeError('busy')),
                  patch.object(run.subprocess,'Popen') as popen,
                  patch.dict(os.environ,{'NCCL_BUFFSIZE':'999','NCCL_P2P_LEVEL':'LOC',
                                         'NCCL_MIN_CTAS':'2','NCCL_DEBUG':'INFO'}),
                  self.assertRaisesRegex(RuntimeError,'busy')):
                run.run(Path(tmp),'A-'+profile,[],False,False,group='numa0',protocol=True)
            env = prepared.call_args.kwargs['env']
            self.assertEqual({k:v for k,v in env.items() if k.startswith('NCCL_')}, protocols.PROFILES[profile])
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'0,3,1,4')
            popen.assert_not_called()

    def test_no_ambiguous_mode(self):
        for args in [['--protocol','buf1'],['--reverse-groups'],['--protocol','buf1','--trace'],
                     ['--protocol','buf1','--gpu-group','numa0','A-LOC'],
                     ['--protocol','unknown','--gpu-group','numa0']]:
            with patch.object(sys,'argv',['h3-perf',*args]), redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                run.main()

    def test_slowest_rank_per_trial(self):
        # A different rank can dominate each trial.
        samples = [[9,1,1,1,9], [1,9,1,1,1], [1,1,9,1,1], [1,1,1,9,1]]
        rows = [dict(nccl=[2,30,7],rank=i,tp=v,sp=v) for i,v in enumerate(samples)]
        self.assertEqual(screen.aggregate(rows,'buf1','0,3,1,4')['tp_ms'],9)
        for bad in (rows[:3], [rows[0]]*4, [*rows[:3],dict(rows[3],tp=[0]*5)]):
            with self.assertRaises(ValueError):
                screen.aggregate(bad,'buf1','0,3,1,4')


if __name__ == '__main__':
    unittest.main()
