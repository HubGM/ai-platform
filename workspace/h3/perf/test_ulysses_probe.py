"""Offline Ulysses harness tests. No CUDA, torch import, workers or HTTP."""
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import ulysses_probe as probe


class UlyssesTest(unittest.TestCase):
    def test_exchange_layout_and_reverse(self):
        self.assertEqual([[probe.DEVICES[i] for i in pair] for pair in probe.GROUPS],
                         [[0,1],[3,4]])
        self.assertEqual(probe.LOCAL, (1, 19904, 28, 128))
        self.assertEqual(probe.GLOBAL, (1, 39808, 14, 128))
        pg = SimpleNamespace(group_name='test')
        comm, ce = MagicMock(), MagicMock()
        qkv = ('q', 'k', 'v')
        forward = ('q2', 'k2', 'v2')
        comm.all_to_all_4D.side_effect = [*forward, 'q']
        ce.ulysses_qkv_fwd_group.return_value = forward
        ce.ulysses_o_rev.return_value = 'q'
        for mode in probe.MODES:
            self.assertEqual(probe.exchange(mode,qkv,pg,comm,ce), (*forward,'q'))
        self.assertEqual([call.args for call in comm.all_to_all_4D.call_args_list],
                         [(x,2,1) for x in qkv]+[('q2',1,2)])
        self.assertTrue(all(c.kwargs['group'] is pg for c in comm.all_to_all_4D.call_args_list))
        ce.ulysses_qkv_fwd_group.assert_called_once_with(*qkv, 'test', 2)
        ce.ulysses_o_rev.assert_called_once_with('q2','test',2)

    def test_reject_corrupted_k(self):
        torch = SimpleNamespace(bfloat16='bf16',equal=lambda x,y:x is y)
        q = SimpleNamespace(shape=probe.LOCAL,dtype='bf16')
        a = [SimpleNamespace(shape=probe.GLOBAL,dtype='bf16') for _ in range(3)]+[q]
        probe.verify(torch,[q],a,a)
        with self.assertRaisesRegex(ValueError,'mismatch'):
            probe.verify(torch,[q],a,[a[0],a[2],a[2],q])
        with self.assertRaisesRegex(ValueError,'restore'):
            probe.verify(torch,[object()],a,a)

    def test_max_before_median(self):
        rows = [dict(verified=True, gpu=gpu, rank=i, ce_workspace_mib=408,
                     trials={k:[dict(cuda_ms=v,peak_extra_mib=i) for v in (i+1,4-i)]
                             for k in probe.MODES}) for i,gpu in enumerate(probe.DEVICES)]
        result = probe.summarize(rows,2)
        self.assertEqual(result['nccl']['median_ms'],4)
        self.assertEqual(result['ce']['peak_extra_mib'],3)
        self.assertEqual(result['ce']['workspace_mib'],408)
        with self.assertRaisesRegex(ValueError,'missing'):
            probe.summarize(rows,3)
        rows[0]['trials']['ce'][0]['cuda_ms'] = float('nan')
        with self.assertRaisesRegex(ValueError,'timing'):
            probe.summarize(rows,2)
        with self.assertRaisesRegex(ValueError,'ranks'):
            probe.summarize(rows[:3],2)

    def test_timeout_stops_all_owned_groups(self):
        procs = [MagicMock(pid=i) for i in range(4)]
        for p in procs:
            p.poll.return_value = None
        with TemporaryDirectory() as tmp, patch.object(probe.subprocess,'Popen',side_effect=procs), \
                patch.object(probe.os,'killpg') as stop, self.assertRaises(TimeoutError):
            probe.launch(Path(tmp),{},[],0)
        for p in procs:
            stop.assert_any_call(p.pid,signal.SIGTERM)
            p.wait.assert_called_once()


if __name__ == '__main__':
    unittest.main()
