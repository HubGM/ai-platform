"""Synthetic E5 kernel events. No GPU, model or profiler is needed."""
from decimal import Decimal
import json
import unittest

import ops_profile as ops


def blocks():
    return [ops.Kernel(2*i,1.,'private',grid,'GEMM' if role else 'other',op)
            for i,(op,grid,role) in enumerate(ops.BLOCK*200)]


class OperatorTests(unittest.TestCase):
    def test_infer_only_complete_36_launch_blocks(self):
        items = blocks()
        labels = ops.assign(items)
        self.assertEqual(len(labels),7200)
        self.assertEqual([labels[i] for i in (1,20,25,31)],['qkv','out_proj','fc1','fc2'])
        self.assertEqual([labels[i] for i in (10,12,14,17,19)],
                         ['pack_q','pack_k','pack_v','pack_output','unpack_output'])
        for invalid in (items[:-1],items[1:],items[:4]+items[5:]):
            with self.assertRaises(ValueError):
                ops.assign(invalid)
        items[1] = items[1]._replace(grid=(2488,14,1))
        with self.assertRaisesRegex(ValueError,'sequence'):
            ops.assign(items)

    def test_durations_and_unattributed_symbols(self):
        items = blocks()
        items.insert(0,ops.Kernel(0.,1.,'private_device_path',(1,1,1),'other','unclassified'))
        ref = dict(rank=0,gpu=3,kernels=7201,full=dict(span_ms=14.399,busy_ms=7.2,gap_ms=7.199))
        summary,families,rows,details = ops.aggregate(items,ref)
        self.assertEqual((summary['sum_ms'],summary['union_ms']),(7.201,7.2))
        self.assertEqual(sum(r['calls'] for r in rows),7201)
        self.assertEqual(sum(r['calls'] for r in details),7201)
        self.assertAlmostEqual(sum(r['pct_of_sum'] for r in families),100,places=4)
        self.assertEqual([r['calls'] for r in rows if r['scope']=='unassigned'],[1])
        self.assertNotIn('private',json.dumps([summary,families,rows]))
        self.assertIn('private_device_path',json.dumps(details))
        with self.assertRaisesRegex(ValueError,'union'):
            ops.aggregate(items,dict(ref,kernels=7200))

    def test_kernel_filter_and_collective_metadata(self):
        event = dict(cat='kernel',ph='X',name='ncclDevKernel_SendRecv',dur=2.,ts=4.,
                     args=dict(device=0,grid=[4,1,1]))
        items = list(ops.read([event,dict(event,cat='cpu_op'),dict(event,dur=0.)],0))
        self.assertEqual([k.op for k in items],['unspecified'])
        event['args'].update({'Collective name':'all_to_allv','In msg nelems':71335936})
        self.assertEqual(next(ops.read([event],0)).op,'all_to_allv_71335936')
        for bad in (dict(event,dur=-1),dict(event,ts=float('nan')),
                    dict(event,args=dict(device=0,grid=[1,0,1]))):
            with self.assertRaises(ValueError):
                list(ops.read([bad],0))
        with self.assertRaises(ValueError):
            list(ops.read([event],1))

    def test_decimal_clock_preserves_short_kernels(self):
        event = dict(cat='kernel',ph='X',name=ops.GATE,dur=Decimal('0.001'),
                     ts=Decimal('6720448760830.623'),args=dict(device=0,grid=[1,1,1]))
        second = dict(event,ts=event['ts']+event['dur'])
        kernels = list(ops.read([event,second],0))
        self.assertEqual(kernels[1].start,.001)
        self.assertEqual(kernels[0].start+kernels[0].us,kernels[1].start)

    def test_only_known_labels_survive(self):
        self.assertEqual(ops.classify('triton_poi_fused_add_0',{}),('Inductor','triton_poi_fused_add_0'))
        self.assertEqual(ops.classify('triton_unknown_name',{}),('Inductor','unclassified'))
        self.assertEqual(ops.classify('/private/path',{}),('other','unclassified'))
        self.assertEqual(ops.classify(ops.GATE_NORM,{}),('Triton',ops.GATE_NORM))


if __name__ == '__main__':
    unittest.main()
