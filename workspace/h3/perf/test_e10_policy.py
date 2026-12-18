"""CPU-only tests of the E10 candidate filter, agreement and collective dependencies."""
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import e10_policy as policy
from test_e9_pipeline import Tensor


class TestPolicy(unittest.TestCase):
    def test_candidate_precedence_and_veto(self):
        rows = [dict(rank=p, layer=l, tokens=n, first_4='none', first_2='none',
                     different_2=0, different_4=0, split_b=0, split_a=0, split_skip=0,
                     split_final=0, single4_vs_serial=0, dual4_vs_serial=0)
                for p in range(4) for l in (0,24,49) for n in (32,64,96)]
        rows[1]['split_b'] = 1
        rows[2]['first_4'] = 'fc1_shrink0'
        rows[2]['different_2'] = 1
        self.assertEqual(policy.candidates(rows, [32,64,96]), {32:4, 64:2})
        with self.assertRaises(ValueError):
            policy.candidates(rows[:-1], [32,64,96])

    def test_same_shape_or_stop(self):
        self.assertEqual(policy.consensus([[32,2]]*4), 2)
        self.assertEqual(policy.consensus([[32,4]]*4), 4)
        self.assertEqual(policy.consensus([[32,8]]*4), 1)
        self.assertEqual(policy.consensus([[32,2]]*3+[[32,4]]), 1)
        with self.assertRaises(ValueError):
            policy.consensus([[32,2]]*3+[[64,2]])

    def test_routes(self):
        events = []
        group = object()

        def submit(t, group, async_op):
            self.assertTrue(async_op)
            events.append(t.tag)
            return SimpleNamespace(wait=lambda: events.append('wait'+t.tag))

        def compute(a, r, i):
            self.assertEqual((r.tag, i.tag), ('r'+a.tag[1:], 'i'+a.tag[1:]))
            events.append('M'+a.tag[1:])
            return Tensor('x'+a.tag[1:]), Tensor('B'+a.tag[1:])

        def cat(xs):
            events.append('cat'+xs[0].tag[0])

        def other(*args):
            events.append(args[-1])

        votes = []
        def gather(target, src):
            events.append('gather')
            votes[:] = [src.data]*4

        dist = SimpleNamespace(all_reduce=submit, all_gather_into_tensor=gather,
                               get_world_size=lambda g=None: 4 if g is None else 2)
        torch = SimpleNamespace(distributed=dist, int64='int64', bfloat16='bf16', cat=cat,
                                tensor=lambda x, **kw: SimpleNamespace(data=x, **kw),
                                empty=lambda *args, **kw: SimpleNamespace(
                                    view=lambda *args: SimpleNamespace(tolist=lambda: votes)))
        modules = {'torch':torch, 'torch.distributed':dist, 'e9_pipeline':SimpleNamespace(pipeline=other)}

        class Input(Tensor):
            def tensor_split(self, n):
                assert n == 2
                return [Tensor(self.tag+str(i)) for i in range(2)]

        def run(n, call):
            return policy.adaptive(Input('A', n), Input('r', n), Input('i', n), compute, group, 'auto', call)

        with patch.dict(sys.modules, modules), patch.object(policy.os, 'write') as logs, \
                patch.object(policy, 'TABLE', {32:4,64:2}), patch.object(policy, '_choice', None):
            run(32,0)
            run(32,1)
            with self.assertRaises(RuntimeError):
                run(64,2)
            run(64,200)
            run(96,400)
            self.assertEqual(logs.call_count, 3)
            self.assertEqual(events, ['gather','dual4','dual4','gather','A0','A1','waitA0','M0','B0',
                                      'waitA1','M1','B1','catx','waitB0','waitB1','catB','gather','moved'])

    def test_loads_both_modules_before_the_first_request(self):
        import hashlib
        import json
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import e9_overlay

        if not e9_overlay.LIB.is_dir():
            self.skipTest('requires pinned vLLM source')
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/'A-adaptive'
            folder.mkdir()
            (folder/'policy.json').write_text(json.dumps({19904:4, 17344:2, 17376:2}))
            (folder/'schedule.json').write_text('["auto"]')
            sources = e9_overlay.files(folder)
            for name, data in sources.items():
                (folder/name).write_bytes(data)
            src = sources['minimax_h3_blocks.py'].decode()
            helper = src[src.index('_e9_schedule = '):src.index('def _e78_receipt():')]
            scope = dict(torch=SimpleNamespace(compiler=SimpleNamespace(disable=lambda f:f)))
            with patch.object(sys, 'path', [str(folder), *sys.path]), patch.dict(sys.modules):
                for name in ('e9_pipeline', 'e10_policy'):
                    sys.modules.pop(name, None)
                exec(helper, scope)
                self.assertIs(scope['_e9_pipeline'], sys.modules['e10_policy'].adaptive)
            for name in ('e9_pipeline', 'e10_policy'):
                expected = hashlib.sha256(sources[name+'.py']).hexdigest()
                self.assertEqual((folder/f'{name}.{os.getpid()}.sha256').read_text(), expected)
