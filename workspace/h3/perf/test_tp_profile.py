"""CPU-only tests for E7/E8 stream overlap and capture sequencing."""
from decimal import Decimal
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import tp_profile as tp


def kernel(symbol, start, duration, stream=7, device=0):
    return dict(ph='X',cat='kernel',name=symbol,ts=start,dur=duration,
                args=dict(device=device,stream=stream))


GEMM = 'void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_PRIVATE>'
NCCL = 'ncclDevKernel_AllReduce_Sum_bf16_RING_LL'


class ProfileTests(unittest.TestCase):
    def test_overlap_uses_unions_and_excludes_host_activity(self):
        events = [
            kernel(NCCL,3000,3000,28), kernel(NCCL,1000,3000,14),
            kernel(GEMM,0,2000), kernel(GEMM,1000,2000,9), kernel('norm',5000,2000),
            dict(kernel(NCCL,0,9000),cat='cpu_op'),
            dict(kernel(GEMM,0,9000),cat='gpu_memcpy'),
            kernel('norm',60000,0),
        ]
        row = tp.summarize(events,0,'dual4')
        self.assertEqual((row['nccl_kernels'],row['allreduce_kernels'],row['gemm_kernels']),(2,2,2))
        self.assertEqual((row['nccl_streams'],row['gemm_streams']),('14|28','7|9'))
        self.assertEqual((row['nccl_sum_ms'],row['nccl_ms']),(6,5))
        self.assertEqual((row['gemm_sum_ms'],row['gemm_ms']),(4,3))
        self.assertEqual((row['non_nccl_sum_ms'],row['non_nccl_ms']),(6,5))
        self.assertEqual((row['span_ms'],row['busy_ms'],row['gap_ms']),(7,7,0))
        self.assertEqual((row['shared_ms'],row['overlap_pct']),(3,60))
        self.assertEqual((row['gemm_shared_ms'],row['gemm_overlap_pct']),(2,40))
        self.assertNotIn('PRIVATE',json.dumps(row,allow_nan=False))
        self.assertTrue(all(type(v) in (int,float,str) for v in row.values()))

    def test_decimal_times_and_disjoint_streams(self):
        large = Decimal('6720448760830.623')
        events = [kernel(NCCL,large,Decimal('5.504'),28),
                  kernel(GEMM,large+Decimal('5.504'),Decimal('2.085'))]
        row = tp.summarize(events,0,'native')
        self.assertEqual((row['shared_ms'],row['gemm_overlap_pct']),(0,0))

    def test_incomplete_or_corrupt_trace(self):
        events = [kernel(NCCL,0,1),kernel(GEMM,1,1)]
        conv = kernel('sm80_xmma_fprop_implicit_gemm_tf32',0,1)
        for bad in [events[:1],events[1:],events[:1]+[conv],events+[kernel(GEMM,0,-1)],
                    events+[kernel(GEMM,0,float('nan'))],events+[kernel(NCCL,0,1,device=1)],
                    events+[kernel(GEMM,0,1,stream=None)]]:
            with self.assertRaises(ValueError):
                tp.summarize(bad,0,'native')

    @unittest.skipUnless(find_spec('ijson'),'requires ijson')
    def test_read_chrome_trace(self):
        with TemporaryDirectory() as root:
            p = Path(root)/'test.json'
            p.write_text(json.dumps(dict(traceEvents=[kernel(GEMM,0,1000),kernel(NCCL,500,500)])))
            self.assertEqual(tp.analyze(p,0,'native')['gemm_overlap_pct'],100)

    def test_one_call_and_host_sync_inside_capture(self):
        order = []
        class Capture:
            def __enter__(self):
                order.append('enter')
                return self

            def __exit__(self,*args):
                order.append('exit')

            def export_chrome_trace(self,path):
                Path(path).touch()
                order.append('export')

        torch = Mock()
        torch.cuda.synchronize.side_effect = lambda: order.append('sync')
        torch.profiler.profile.return_value = Capture()
        with TemporaryDirectory() as root, patch.object(tp,'analyze') as read:
            args = torch,Path(root),1,'dual2',lambda: order.append('call')
            tp.profile(*args,ready=lambda: order.append('ready'))
            self.assertEqual(order,['sync','enter','ready','call','sync','exit','export'])
            read.assert_called_once_with(Path(root)/'traces/dual2-rank1.json',1,'dual2')
            with self.assertRaises(FileExistsError):
                tp.profile(*args)
            with self.assertRaises(ValueError):
                tp.profile(torch,Path(root),0,'../invalid',lambda:None)
