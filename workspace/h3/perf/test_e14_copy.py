"""CPU-only checks for E14.2 input order, rank evidence and decision thresholds."""
from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import e12_ce
import e14_copy as bench
import e14_copy_ce as op


class CopyOrderTests(unittest.TestCase):
    def test_control_and_balance(self):
        self.assertIs(op.OPERATORS['A'], e12_ce.attention)
        self.assertNotIn('e14_copy_ce', bench.base.experiment.__globals__)
        for follow in (None, 'B', 'C'):
            plan = bench.settings(follow)
            names = list(bench.choices(plan['splits']))
            runs = [bench.order(names, i) for i in range(plan['iters'])]
            count = 6 if follow else 5
            self.assertEqual(len(names), count + 1)
            for col in zip(*runs):
                self.assertEqual(Counter(col), dict.fromkeys(names, count))
            pairs = Counter(pair for row in runs for pair in zip(row, row[1:]))
            self.assertEqual(len(pairs), count*(count+1))
            self.assertEqual(set(pairs.values()), {count})
        with self.assertRaises(ValueError):
            bench.launch(None, {}, [], 10, module='e12_bench')
        with self.assertRaises(ValueError):
            bench.settings('A')
        with self.assertRaises(ValueError):
            op.attention(None, None, None, None, 39777, 'B7', 8)

    def test_submission_and_waits(self):
        # Mock both symmetric-memory slots with slices identified by
        # (group, Q/K/V/O, destination). CUDA is never initialized.
        import torch
        qkv = [SimpleNamespace(device='d', is_cuda=True, dtype=torch.bfloat16,
                               shape=bench.base.SIZE, stride=lambda dim: 1, name=s) for s in 'QKV']
        compute = SimpleNamespace(wait_stream=lambda _: events.append('ready'),
                                  wait_event=lambda _: events.append('second'))
        transfer = SimpleNamespace(wait_stream=lambda _: events.append('wait'),
                                   record_event=lambda: events.append('record'))
        group = SimpleNamespace(group_name='pg')
        buf = SimpleNamespace(data_ptr=lambda: 10, device='d')
        peer = SimpleNamespace(data_ptr=lambda: 20, device='d')
        handle = SimpleNamespace(rank=0, barrier=lambda: events.append('barrier'),
                                 get_buffer=lambda *a: peer, buffer_ptrs=(10, 20))
        api = SimpleNamespace(_get_symm_buffer=lambda *a: buf,
                              _SYMM_WORKSPACES={('d','pg'):SimpleNamespace(handle=handle)})
        class Slot:
            def __init__(self, place, index):
                self.place, self.index = place, index

            def __getitem__(self, key):
                if key == slice(None,3):
                    return SimpleNamespace(unbind=lambda dim: [SimpleNamespace(view=lambda *a:j) for j in range(3)])
                if key == 3:
                    return self.index
                j, rank = key
                assert rank == 0
                want = self.place + 'QKVO'[j] + str(self.index)
                def copy(x, non_blocking):
                    assert non_blocking and x == want
                    events.append(x)
                return SimpleNamespace(copy_=copy)

        def sdpa(*args):
            events.append('sdpa')
            i = events.count('sdpa')-1
            return SimpleNamespace(contiguous=lambda: SimpleNamespace(
                view=lambda *a: [place+'O'+str(i) for place in 'DP']))

        def pack(x, offset, n):
            return [place + x.name + str(int(offset > 0)) for place in 'DP']

        fake = dict(STREAMS={('d','pg'):transfer}, sdpa=sdpa, pack=pack, restore=lambda a:a,
                    views=lambda b,h:[Slot('D' if b is buf else 'P', i) for i in range(2)])
        for tag, middle in [('A7','barrier ready PQ1 DQ1 PK1 DK1 PV1 DV1'),
                            ('B7','barrier ready PQ1 PK1 PV1 DQ1 DK1 DV1'),
                            ('C7','DQ1 DK1 DV1 barrier ready PQ1 PK1 PV1')]:
            events = []
            with patch.dict(op.OPERATORS[tag[0]].__globals__, fake), torch.no_grad(), \
                    patch.dict(sys.modules, {'vllm_omni.diffusion.distributed': SimpleNamespace(a2a_permute=api)}), \
                    patch.object(torch.distributed, 'get_rank', return_value=0), \
                    patch.object(torch.distributed, 'get_world_size', return_value=2), \
                    patch.object(torch.cuda, 'current_stream', return_value=compute), \
                    patch.object(torch.cuda, 'stream', return_value=nullcontext()):
                self.assertEqual(op.attention(*qkv, group, 39777, tag, 7), [0,1])
            self.assertEqual(events, ('wait barrier PQ0 DQ0 PK0 DK0 PV0 DV0 ' + middle +
                          ' barrier record sdpa wait PO0 DO0 barrier second sdpa wait PO1 DO1 barrier ready').split())

    def test_gpu_trace_checks(self):
        for tag, middle in [('A7','PDPDPD'), ('B7','PPPDDD'), ('C7','DDDPPP')]:
            events = [dict(ph='X',cat='gpu_memcpy',ts=step*10,dur=5,
                          name='Memcpy PtoP' if ch=='P' else 'Memcpy DtoD',
                          args=dict(device=0,stream=1,bytes=35667968,fromDevice=0,inDevice=0,toDevice=2))
                      for step,ch in enumerate('PDPDPD'+middle+'PDPD')]
            events += [dict(ph='X',cat='kernel',ts=t,dur=length,name='cudnn_sdpa',args=dict(device=0,stream=2))
                       for t,length in [(90,22),(116,18)]]
            row = bench.gaps(events, 0, tag)
            self.assertEqual(row['sdpa_gap_ms'], .004)
            self.assertEqual(row['q_to_k_ms'], .015 if tag == 'A7' else .005)
            with self.assertRaises(ValueError):
                bench.gaps(events, 0, 'A7' if tag != 'A7' else 'B7')
            events[11]['dur'] = 8
            with self.assertRaises(ValueError):
                bench.gaps(events, 0, tag)

    def test_measured_gate(self):
        plan = bench.settings(None)
        names = list(bench.choices(plan['splits']))
        rows = []
        for rank, gpu in enumerate(plan['order']):
            data = dict(rank=rank, gpu=gpu, checks=[], profiles=[], trials=[])
            rows.append(data)
            for v in bench.VALID:
                for name in names:
                    data['profiles'].append(dict(valid=v, name=name, rank=rank, shared_ms=3.))
                for layer in plan['layers']:
                    for phase in ('before','after'):
                        for name in names:
                            data['checks'].append(dict(rank=rank, valid=v, layer=layer, phase=phase, name=name,
                                                       finite=True, differing=0))
                    for step in range(30):
                        for pos,name in enumerate(bench.order(names,step)):
                            ms = 60 + rank - {'B7':1.5, 'C7':2. if v==39777 else 1.49}.get(name,0.)
                            data['trials'].append(dict(valid=v, layer=layer, step=step, name=name,
                                                       position=pos, ms=ms, peak_mib=500.))
        trials, checks, profiles = bench.validated(rows, plan)
        self.assertEqual((len(trials),len(checks),len(profiles)), (1080,288,48))
        result = bench.aggregate(trials, profiles)
        self.assertEqual({r['name'] for r in result if r['eligible']}, {'B7'})
        self.assertEqual({r['median_ms'] for r in result if r['eligible']}, {61.5})
        rows[1]['checks'][-1]['differing'] = 1
        with self.assertRaises(ValueError):
            bench.validated(rows, plan)
        rows[1]['checks'][-1]['differing'] = 0
        rows[1]['trials'].pop()
        with self.assertRaises(ValueError):
            bench.validated(rows, plan)
