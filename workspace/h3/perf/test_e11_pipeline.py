"""CPU-only order, aliasing and launch checks for the H3 block epilogue."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import e11_pipeline


class Tensor:
    is_cuda, device, dtype = True, 'cuda', 'bf16'

    def __init__(self, tag, n, storage=None):
        self.tag, self.storage = tag, object() if storage is None else storage
        self.shape = (n, 5376)
        if tag.startswith('i'):
            self.shape, self.dtype = (n,), 'long'
        self.ndim = len(self.shape)

    def __len__(self):
        return self.shape[0]

    def stride(self, dim):
        if self.ndim == 1 or dim == 1:
            return 1
        return 6*5376 if self.tag == 'gate' else 5376

    def untyped_storage(self):
        return SimpleNamespace(data_ptr=lambda: self.storage)

    def is_contiguous(self):
        return self.tag != 'gate'

    def tensor_split(self, chunks):
        return [Tensor(self.tag+str(i), len(self)//chunks, self.storage) for i in range(chunks)]


class Schedule(unittest.TestCase):
    def replay(self, chunks, reuse, *, n=19904, framework=False, alias=False, grad=False, tp=2):
        calls = []
        pg = object()
        a, r, ids, gate = Tensor('A', n), Tensor('r', n), Tensor('i', n), Tensor('gate', 3)
        if alias:
            r.storage = a.storage

        def compute(x, residual, indices):
            i = x.tag[1:]
            self.assertEqual((residual.tag, indices.tag), ('r'+i, 'i'+i))
            self.assertIs(residual.storage, r.storage)
            self.assertIs(indices.storage, ids.storage)
            calls.append('M'+i)
            return Tensor('s'+i, len(x)), Tensor('B'+i, len(x))

        def submit(x, group, async_op=False):
            self.assertIs(group, pg)
            self.assertIs(async_op, chunks > 1)
            calls.append(x.tag)
            if async_op:
                return SimpleNamespace(wait=lambda: calls.append('wait'+x.tag))

        def native(x):
            calls.append('native'+x.tag)
            return Tensor(x.tag, len(x))

        def cat(parts):
            tag = parts[0].tag[0]
            self.assertEqual([p.tag for p in parts], [tag+str(i) for i in range(chunks)])
            calls.append('cat'+tag)
            return Tensor(tag, sum(map(len, parts)))

        def finish(s, g, b, indices):
            self.assertEqual((s.tag, b.tag, g, indices, len(b), len(s)), ('s', 'B', gate, ids, n, n))
            calls.append('gate')
            return Tensor('done', n)

        def into(dst, s, g, b, indices, *layout, **config):
            i = dst.tag[1:]
            self.assertIs(dst.storage, a.storage)
            self.assertEqual((s.tag, b.tag, g, indices.tag), ('s'+i, 'B'+i, gate, 'i'+i))
            self.assertEqual(layout, (5376, 5376, 5376, 6*5376, 5376, 1, 0))
            self.assertEqual(config, dict(block_n=8192, num_warps=8))
            calls.append('gate'+i)

        dist = SimpleNamespace(get_world_size=lambda _: tp, all_reduce=submit)
        torch = SimpleNamespace(distributed=dist, cat=cat, bfloat16='bf16', long='long', int32='int32', is_grad_enabled=lambda: grad)
        indexed = SimpleNamespace(indexed_gate=finish, _indexed_gate_kernel={(n//chunks,): into})
        with patch.dict(sys.modules, {
            'torch': torch, 'torch.distributed': dist,
            'vllm.distributed': SimpleNamespace(tensor_model_parallel_all_reduce=native),
            'vllm_omni.diffusion.layers.indexed_modulation': indexed,
        }):
            result = e11_pipeline.run(a, r, ids, compute, pg, gate, chunks, reuse, framework=framework)
        self.assertEqual(result.shape, a.shape)
        self.assertEqual(result is a, reuse)
        return calls

    def test_whole_tensor(self):
        self.assertEqual(self.replay(1, False), ['A', 'M', 'B', 'gate'])
        self.assertEqual(self.replay(1, False, framework=True), ['nativeA', 'M', 'nativeB', 'gate'])

    def test_deferred_waits_and_direct_writes(self):
        for chunks in (2, 4, 8):
            prefix = [f'A{i}' for i in range(chunks)]
            for i in range(chunks):
                prefix.extend([f'waitA{i}', f'M{i}', f'B{i}'])
            joined = ['cats', *(f'waitB{i}' for i in range(chunks)), 'catB', 'gate']
            direct = []
            for i in range(chunks):
                direct.extend([f'waitB{i}', f'gate{i}'])
            for n in (32, 8992, 17344, 17376, 19904, 65536):
                self.assertEqual(self.replay(chunks, False, n=n), prefix+joined)
                self.assertEqual(self.replay(chunks, True, n=n), prefix+direct)

    def test_reject_invalid_calls(self):
        for options in (dict(n=31), dict(n=19905), dict(n=65568), dict(grad=True), dict(alias=True),
                        dict(tp=4), dict(framework=True)):
            with self.assertRaises(ValueError):
                self.replay(4, True, **options)
        for chunks in (1, 3, 4.0, True):
            with self.assertRaises(ValueError):
                self.replay(chunks, True)
