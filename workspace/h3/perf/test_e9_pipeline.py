"""Trace the dependency graph without CUDA. One wait per collective in every split mode."""
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import e9_pipeline


class Tensor:
    ndim, device, is_cuda, dtype = 2, 'cuda', True, 'bf16'

    def __init__(self, tag, n=7):
        self.tag, self.shape = tag, (n, 5376)

    def __len__(self):
        return self.shape[0]

    def is_contiguous(self):
        return True

    def tensor_split(self, n):
        assert n == 4
        q, r = divmod(len(self), n)
        return [Tensor(f'{self.tag}{i}', q + int(i < r)) for i in range(n)]


class Schedule(unittest.TestCase):
    def simulate(self, mode, n=7, tp=2):
        calls = []
        pg = object()

        def submit(t, group, async_op=False):
            self.assertIs(pg, group)
            calls.append(t.tag)
            if async_op:
                return SimpleNamespace(wait=lambda: calls.append('wait'+t.tag))

        def compute(x, r, ids):
            i = x.tag[1:]
            self.assertEqual((r.tag, ids.tag, len(r), len(ids)), ('r'+i, 'i'+i, len(x), len(x)))
            calls.append('M'+i)
            return Tensor('x'+i, len(x)), Tensor('B'+i, len(x))

        def cat(parts):
            self.assertEqual([int(p.tag[1:]) for p in parts], [0, 1, 2, 3])
            calls.append('cat'+parts[0].tag[0])
            return Tensor(parts[0].tag[0], sum(map(len, parts)))

        def native(t):
            calls.append('native'+t.tag)
            return Tensor(t.tag, len(t))

        dist = SimpleNamespace(get_world_size=lambda g: tp, all_reduce=submit)
        torch = SimpleNamespace(bfloat16='bf16', distributed=dist, cat=cat)
        vllm_dist = SimpleNamespace(tensor_model_parallel_all_reduce=native)
        modules = {'torch': torch, 'torch.distributed': dist, 'vllm.distributed': vllm_dist,
                   'vllm': SimpleNamespace(distributed=vllm_dist)}
        with patch.dict(sys.modules, modules):
            x, b = e9_pipeline.pipeline(Tensor('A', n), Tensor('r', n), Tensor('i', n), compute, pg, mode)
        self.assertEqual((x.tag, b.tag, len(x), len(b)), ('x', 'B', n, n))
        return calls

    def test_whole_reductions(self):
        self.assertEqual(self.simulate('torch'), ['A', 'M', 'B'])
        self.assertEqual(self.simulate('moved'), ['nativeA', 'M', 'nativeB'])
        for kwargs in (dict(mode='dual4', n=3), dict(mode='bad'), dict(mode='single4', tp=1)):
            with self.assertRaises(ValueError):
                self.simulate(**kwargs)

    def test_order_and_waits(self):
        for mode in ('serial4', 'single4', 'dual4'):
            expected = []
            for i in range(4):
                expected.append(f'A{i}')
                if mode != 'dual4':
                    expected.append(f'waitA{i}')
            for i in range(4):
                if mode == 'dual4':
                    expected.append(f'waitA{i}')
                expected.extend([f'M{i}', f'B{i}'])
                if mode == 'serial4':
                    expected.append(f'waitB{i}')
            expected.append('catx')
            if mode != 'serial4':
                expected.extend(f'waitB{i}' for i in range(4))
            expected.append('catB')
            for n in (7, 8992, 19904):
                self.assertEqual(self.simulate(mode, n), expected)
