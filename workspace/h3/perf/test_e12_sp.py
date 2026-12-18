"""CPU-only exchange layout, launch/wait schedule and evidence integrity."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import e12_sp as sp
import e12_bench as bench


class HeadSplitTests(unittest.TestCase):
    def test_ulysses_round_trip(self):
        import torch
        # Source rank, rows, QKV, heads and width. V is a row-strided view.
        x = torch.arange(2*8*3*28*4).view(2,8,3,28,4)[:, :, 2]
        for h in range(1, 14):
            outputs = [[], []]
            for offset, n in [(0, h), (h, 14-h)]:
                sent = torch.stack([sp.pack(t.unsqueeze(0), offset, n) for t in x])
                self.assertTrue(sent.is_contiguous())
                for dst in range(2):
                    expected = x[:, :, dst*14+offset:dst*14+offset+n]
                    self.assertTrue(torch.equal(sent[:, dst], expected))
                # Identity attention and reverse exchange.
                for src in range(2):
                    outputs[src].append(sent[src])
            for src in range(2):
                out = sp.restore(outputs[src])
                self.assertEqual(out.shape, (1,8,28,4))
                self.assertTrue(out.is_contiguous())
                self.assertTrue(torch.equal(out[0], x[src]))

    def test_full_prefix_and_inverse_with_delayed_receives(self):
        # Reconstruct each rank independently. Release a receive only upon
        # wait(), validating each send against a full-sequence CPU oracle.
        from contextlib import nullcontext
        import torch
        import torch.distributed as dist
        shape, valid = (1, 8, 28, 128), 13
        x = torch.randn(2, 8, 3, 28, 128, dtype=torch.bfloat16,
                        generator=torch.Generator().manual_seed(1209))
        q, k, v = [t.flatten(0,1).unsqueeze(0) for t in x.unbind(dim=2)]
        oracle = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1,2), k[:, :valid].transpose(1,2), v[:, :valid].transpose(1,2)
        ).transpose(1,2).reshape(2,8,2,14,128)

        def transport(target, source, group, async_op):
            idx = len(sent)
            sent.append(idx)
            first = idx < 3 or idx == 6
            sl = slice(0,3) if first else slice(3,14)
            if idx < 6:
                full = x[:, :, idx % 3].unflatten(2,(2,14))[:, :, :, sl]
            else:
                full = oracle[:, :, :, sl].transpose(0, 2)
            expected = full[peer].transpose(0,1)
            torch.testing.assert_close(source, expected, rtol=0, atol=0)
            target.fill_(float('nan'))
            return SimpleNamespace(wait=lambda: target.copy_(full[:, :, peer]))

        with torch.no_grad(), patch.object(sp, 'SHAPE', shape), \
                patch.object(torch.Tensor, 'is_cuda', True), patch.object(dist, 'get_world_size', return_value=2), \
                patch.object(torch.nn.attention, 'sdpa_kernel', return_value=nullcontext()), \
                patch.object(dist, 'all_to_all_single', side_effect=transport):
            for peer in (0,1):
                for overlap in (False, True):
                    sent = []
                    out = sp.attention(*[t.unsqueeze(0) for t in x[peer].unbind(1)], object(), valid, 3, overlap)
                    self.assertEqual(len(sent),8)
                    torch.testing.assert_close(out[0],oracle[peer].flatten(1,2),rtol=0,atol=0)

    def test_wait_order(self):
        import torch
        import torch.distributed as dist
        shape = (1, 8, 28, 128)
        x = torch.zeros(shape, dtype=torch.bfloat16)
        ops = []
        calls = []

        def transport(target, source, group, async_op):
            self.assertTrue(async_op)
            idx = len(calls)
            calls.append(source.shape[2])
            ops.append(f'a{idx}')
            target.copy_(source)
            return SimpleNamespace(wait=lambda:ops.append(f'w{idx}'))

        def compute(q, k, v, valid, scale):
            ops.append(f'c{q.size(2)}')
            return q

        with torch.no_grad(), patch.object(sp, 'SHAPE', shape), patch.object(sp, 'sdpa', compute), \
                patch.object(torch.Tensor, 'is_cuda', True), patch.object(dist, 'get_world_size', return_value=2), \
                patch.object(dist, 'all_to_all_single', side_effect=transport):
            sp.attention(x,x,x,object(),15,3,True)
            self.assertEqual(calls, [3]*3+[11]*3+[3,11])
            self.assertEqual(ops, 'a0 a1 a2 a3 a4 a5 w0 w1 w2 c3 a6 w3 w4 w5 c11 a7 w6 w7'.split())
            calls.clear()
            ops.clear()
            sp.attention(x,x,x,object(),15,3,False)
            self.assertEqual(calls, [3]*3+[11]*3+[3,11])
            self.assertEqual(ops, 'a0 w0 a1 w1 a2 w2 a3 w3 a4 w4 a5 w5 c3 a6 w6 c11 a7 w7'.split())
            for valid, h, async_mode in [(17,3,True),(1,3,True),(15,0,True),(15,14,True)]:
                with self.assertRaises(ValueError):
                    sp.attention(x,x,x,object(),valid,h,async_mode)

    def test_profile_disentangles_input_and_output(self):
        events = [dict(ph='X', cat='kernel', name=name, ts=ts, dur=dur, args=dict(device=0, stream=i))
                  for name, ts, dur, i in [('nccl', i*1000, 1000, 1) for i in range(8)] +
                  [('cudnn_sdpa',3500,2000,0),('cudnn_sdpa',6000,500,0)]]
        p = bench.timeline(events,0,39777,'overlap_3')
        self.assertEqual((p['input_shared_ms'],p['output_shared_ms'],p['shared_ms']), (2.,.5,2.5))
        with self.assertRaises(ValueError):
            bench.timeline(events,1,39777,'overlap_3')
        with self.assertRaises(ValueError):
            bench.timeline(events[:-1],0,39777,'overlap_3')

    def test_slowest_rank_median_and_incomplete_evidence(self):
        plan = dict(splits=[3], valid=[39777], iters=30)
        rows = []
        names = list(bench.choices([3]))
        for rank, gpu in enumerate(bench.DEVICES):
            checks = [dict(rank=rank,valid=39777,name=n,phase=p,layer=l,differing=0,finite=True)
                      for p in ('before','after') for l in bench.LAYERS for n in names]
            trials = [dict(valid=39777,layer=l,name=n,step=i,position=j,peak_mib=900,
                           ms=(50 if n == 'overlap_3' else 55)+rank)
                      for l in bench.LAYERS for i in range(30) for j,n in enumerate(bench.order(names,i))]
            profiles = [dict(rank=rank,valid=39777,name=n,shared_ms=6 if n=='overlap_3' else 0) for n in names]
            rows.append(dict(rank=rank,gpu=gpu,checks=checks,profiles=profiles,trials=trials))
        final = bench.summarize(rows,plan)['summary'][-1]
        self.assertEqual((final['median_ms'], final['native_saved_ms'],final['candidate']), (53,5,True))
        for key in ('trials', 'profiles', 'checks'):
            partial = deepcopy(rows)
            partial[1][key].pop()
            with self.assertRaises(ValueError):
                bench.summarize(partial, plan)
        rows[0]['profiles'][-1]['shared_ms'] = 0.
        self.assertFalse(bench.summarize(rows, plan)['summary'][-1]['candidate'])
        rows[1]['checks'][0]['differing'] = 1
        with self.assertRaises(ValueError):
            bench.summarize(rows, plan)
