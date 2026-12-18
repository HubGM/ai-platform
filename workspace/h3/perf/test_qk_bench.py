"""Offline tests for E6, CPU tensors only."""
from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import qk_bench as bench


def samples():
    rows = []
    for rank, gpu in enumerate(bench.DEVICES):
        trials = {stage:{mode:[dict(cuda_ms=t*factor,peak_extra_mib=10+rank) for t in (rank+1,4-rank)]
                         for mode,factor in zip(bench.MODES,(1,.5))} for stage in bench.STAGES}
        rows.append(dict(rank=rank,gpu=gpu,bitwise=True,verified_lengths=list(bench.LENGTHS),
                         q_stride=[10752,128,1],k_stride=[10752,128,1],trials=trials))
    return rows


class TestQkBench(unittest.TestCase):
    def test_cli_and_device_group(self):
        self.assertEqual(bench.arguments(['--gpu-group','numa0']).iters,40)
        for args in ([],['--gpu-group','numa1'],['--gpu-group','numa0','--iters','3'],
                     ['--gpu-group','numa0','--timeout','0']):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                bench.arguments(args)
        self.assertEqual([[bench.DEVICES[r] for r in group] for group in bench.GROUPS],
                         [[0,1],[3,4]])

    def test_launch_is_limited_to_named_modules(self):
        with TemporaryDirectory() as tmp, patch.object(bench.subprocess,'Popen') as popen:
            with self.assertRaisesRegex(ValueError,'worker'):
                bench.launch(Path(tmp), {}, [], 1, module='arbitrary')
            popen.assert_not_called()
            popen.return_value.poll.return_value = 0
            bench.launch(Path(tmp), {}, [], 1, module='qk_bench')
            self.assertEqual([c.args[0][-2:] for c in popen.call_args_list],
                             [[str(n),'qk_bench'] for n in range(4)])

    @unittest.skipUnless(find_spec('torch'),'requires CPU tensors')
    def test_layout_and_signed_zero(self):
        import torch
        for length in (1,31):
            packed = torch.arange(length*3*28*128,device='cpu').view(length,3,28,128)
            x = packed[:,0]
            out = bench.send_layout(x)
            self.assertTrue(out.is_contiguous())
            self.assertEqual(out.shape,(2,length,14,128))
            self.assertTrue(torch.equal(out[0],x[:,:14]))
            self.assertTrue(torch.equal(out[1],x[:,14:]))
            q = out.bfloat16()
            k = bench.send_layout(packed[:,1]).bfloat16()
            bench.compare(torch,'local',length,(q,k),(q,k))
            post = [v.view(1,length*2,14,128) for v in (q,k)]
            bench.compare(torch,'with_nccl',length,post,post)
            wrong = q.clone()
            wrong[0,0,0,0] = -0.
            self.assertTrue(torch.equal(q,wrong))
            with self.assertRaisesRegex(ValueError,'Q local'):
                bench.compare(torch,'local',length,(q,k),(wrong,k))
            with self.assertRaisesRegex(ValueError,'K local'):
                bench.compare(torch,'local',length,(q,k),(q,q))
            with self.assertRaisesRegex(ValueError,'layout'):
                bench.compare(torch,'with_nccl',length,(q,k),(q,k))

    def test_critical_rank_and_export(self):
        result,table = bench.summarize(samples(),2)
        for stage in bench.STAGES:
            stats = result[stage]
            self.assertEqual(stats['native']['slowest_median_ms'],4)
            self.assertEqual(stats['native']['peak_extra_mib'],13)
            self.assertEqual(stats['triton']['rank_medians_ms'],[1.25]*4)
            self.assertEqual(stats['saved_pct'],50)
            self.assertEqual([r['first'] for r in table if r['stage'] == stage],['native','triton'])
        self.assertEqual(table[0]['native_rank0_ms'],1)
        self.assertEqual(table[0]['triton_slowest_ms'],2)

    def test_refuse_incomplete_results(self):
        rows = samples()
        for update in (dict(bitwise=False),dict(gpu=9),dict(k_stride=[3584,128,1]),dict(verified_lengths=[19904])):
            with patch.dict(rows[0],update), self.assertRaisesRegex(ValueError,'rank'):
                bench.summarize(rows,2)
        with self.assertRaisesRegex(ValueError,'samples'):
            bench.summarize(rows,3)
        rows[2]['trials']['with_nccl']['triton'][1]['cuda_ms'] = float('nan')
        with self.assertRaisesRegex(ValueError,'samples'):
            bench.summarize(rows,2)


if __name__ == '__main__':
    unittest.main()
