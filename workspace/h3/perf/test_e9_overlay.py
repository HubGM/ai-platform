"""Offline tests for E9 pinning, request order and reduction placement."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Attr
import unittest
from unittest.mock import patch

import e9_overlay as overlay


class OverlayTests(unittest.TestCase):
    def test_schedule_and_guards(self):
        for name in ('A-default', 'A-boundary'):
            self.assertIsNone(overlay.schedule(Path(name)))
        with self.assertRaises(ValueError):
            overlay.schedule(Path('A-dual4'))
        with self.assertRaisesRegex(ValueError, 'source'):
            overlay.blocks('changed', None)
        with patch.object(overlay, 'require_research'), self.assertRaisesRegex(ValueError, 'FrameTurbo4'):
            overlay.configure(Path('A-default'), {})
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/'A-sweep'
            folder.mkdir()
            for plan in ([], None, 'dual4', ['dual8'], ['torch', 1], [['single4']]):
                (folder/'schedule.json').write_text(json.dumps(plan))
                with self.assertRaises(ValueError):
                    overlay.schedule(folder)
            (folder/'schedule.json').write_text(json.dumps(['dual4', 'torch', 'torch']))
            self.assertEqual(overlay.schedule(folder), ('dual4', 'torch', 'torch'))

    def test_forward(self):
        class Row:
            _diffusion_lora_active_slices = (True,)

            def __init__(self, native):
                self.base_layer = Attr(reduce_results=native)

        class MLP:
            fc1 = Attr(_diffusion_lora_active_slices=(True, True))

            def __call__(self, h):
                return h * (2 if self.fc2.base_layer.reduce_results else 1)

        def pipeline(a, residual, ids, compute, group, mode):
            self.assertEqual(group, 'tp')
            actual.append(mode)
            x, local = compute(2 * a.value, residual, ids)
            return x, 2 * local

        def gate(r, gate, a, weight, shift, scale, ids, eps):
            reduced = a.value if isinstance(a, Attr) else a
            self.assertEqual((r, gate, reduced, weight, shift, scale, ids, eps),
                             (3, 4, 6, 7, 8, 9, 'ids', 1e-5))
            return 10, 11

        fake = {'e9_pipeline': Attr(pipeline=pipeline),
                'vllm.distributed': Attr(get_tp_group=lambda: Attr(device_group='tp')),
                'vllm_omni.lora.layers.row_parallel_linear': Attr(OmniRowParallelLinearWithLoRA=Row)}
        for modes in (None, overlay.MODES):
            native = modes is None
            actual = []
            block = Attr(attn=Attr(out_proj=Row(native)), mlp=MLP(), norm2=Attr(weight=7, variance_epsilon=1e-5))
            block.mlp.fc2 = Row(native)
            scope = dict(torch=Attr(compiler=Attr(disable=lambda f: f)), indexed_gate_rms_norm_scale_shift=gate)
            a = Attr(shape=(19904, 5376), value=6 if native else 3)
            args = (block, a, 3, 'ids', 4, 8, 9)
            with patch.dict(sys.modules, fake), patch.object(os, 'write') as log:
                exec(overlay.HELPER % (modes,), scope)
                call = scope['_e9_forward']
                block.layer_index = 1
                with self.assertRaisesRegex(RuntimeError, 'layer order'):
                    call(*args)
                block.layer_index = 0
                block.mlp.fc2.base_layer.reduce_results = not native
                with self.assertRaisesRegex(RuntimeError, 'reduction'):
                    call(*args)
                block.mlp.fc2.base_layer.reduce_results = native
                for request, mode in enumerate(modes or ('boundary', 'boundary'), start=1):
                    a.shape = (19904 // request, 5376)
                    for i in range(200):
                        block.layer_index = i % 50
                        self.assertEqual(call(*args), (10, 22))
                    self.assertEqual(log.call_count, request)
                    receipt = f'E9_TP pid={os.getpid()} calls={request*200} tokens={a.shape[0]} mode={mode}\n'
                    log.assert_called_with(1, receipt.encode())
                self.assertEqual(actual, [mode for mode in (modes or ()) for _ in range(200)])
                if not native:
                    block.layer_index = 0
                    with self.assertRaisesRegex(RuntimeError, 'exhausted'):
                        call(*args)

    @unittest.skipUnless(overlay.LIB.exists(), 'requires the pinned H3 source tree')
    def test_pinned_files_and_receipts(self):
        src = overlay.compile_patch.SOURCE.read_bytes()
        block = 'minimax_h3_blocks.py'
        native = overlay.files(Path('A-default'))
        self.assertEqual(native[block], src+overlay.RECEIPT.encode())
        boundary = overlay.files(Path('A-boundary'))
        self.assertIn(b'@torch.compiler.disable\ndef _e9_forward', boundary[block])
        self.assertNotIn(overlay.INIT.encode(), boundary[block])
        self.assertNotIn('e9_pipeline.py', boundary)
        with patch.dict(overlay.PINS, {'vllm.distributed.communication_op': 'stale'}):
            with self.assertRaisesRegex(ValueError, 'unverified'):
                overlay.files(Path('A-default'))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/'A-sweep'
            folder.mkdir()
            plan = folder/'schedule.json'
            plan.write_text('["moved","torch","dual4"]')
            env = dict(H3_PARTITION='FrameTurbo4', CUDA_VISIBLE_DEVICES='0,3,1,4',
                       H3_GPU_GROUP='numa0', H3_FRAME4_MODE='default')
            with patch.object(overlay, 'require_research'):
                overlay.configure(folder, env)
            path = Path(env['PYTHONPATH'])
            self.assertEqual((path/block).read_text().count(overlay.INIT), 1)
            pids = [17, 18, 19, 20]
            (folder/'rank.json').write_text(json.dumps(dict(workers=[dict(pid=p) for p in pids])))
            for stem in ('minimax_h3_blocks', 'e9_pipeline'):
                digest = sha256((path/f'{stem}.py').read_bytes()).hexdigest()
                for pid in pids:
                    (path/f'{stem}.{pid}.sha256').write_text(digest)
            self.assertEqual(len(overlay.verify(folder)), 64)
            plan.write_text('["dual4","moved","torch"]')
            with self.assertRaisesRegex(ValueError, 'source'):
                overlay.verify(folder)
            plan.write_text('["moved","torch","dual4"]')
            (path/'e9_pipeline.19.sha256').unlink()
            with self.assertRaisesRegex(ValueError, 'receipt'):
                overlay.verify(folder)
