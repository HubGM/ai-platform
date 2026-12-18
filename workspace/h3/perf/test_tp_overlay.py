"""CPU checks for the private A/B adapter. No service or process group."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
from types import SimpleNamespace as Attr
import unittest
from unittest.mock import patch

import tp_overlay as overlay


class AdapterTests(unittest.TestCase):
    def test_only_expected_studies(self):
        for name in ('A-dual3', 'B-dual2', 'A-single16', 'A-serial4', 'A-qk', 'A-dual4\n'):
            with self.assertRaises(ValueError):
                overlay.schedule(name)
        self.assertEqual(overlay.schedule('A-single2'), ('single', 2))
        self.assertEqual(overlay.schedule('A-dual8'), ('dual', 8))
        with self.assertRaisesRegex(ValueError, 'source'):
            overlay.blocks('wrong source', 'A-dual4')
        with patch.object(overlay, 'require_research'), self.assertRaisesRegex(ValueError, 'FrameTurbo4'):
            overlay.configure(Path('A-dual4'), {})

    def test_base_projection_flags(self):
        def row():
            return Attr(reduce_results=True, input_is_parallel=True, bias=None, tp_size=2)
        block = Attr(attn=Attr(out_proj=row()), mlp=Attr(fc2=row()))
        scope = dict(self=block, prefix='blocks.3', layer_index=3, quant_config=None)
        for options in (dict(prefix='token_refiner.blocks.3'), dict(quant_config='fp8')):
            with self.assertRaises(RuntimeError):
                exec(dedent(overlay.INIT), dict(scope, **options))
        exec(dedent(overlay.INIT), scope)
        self.assertFalse(block.attn.out_proj.reduce_results)
        self.assertFalse(block.mlp.fc2.reduce_results)

    def test_real_callback_contract_and_no_double_reduction(self):
        class Row:
            _diffusion_lora_active_slices = (True,)

            def __init__(self):
                self.base_layer = Attr(reduce_results=False)

        class MLP:
            fc1 = Attr(_diffusion_lora_active_slices=(True, True))
            fc2 = Row()

            def __call__(self, x):
                return 5*x

        def gate(r, gate, reduced, weight, shift, scale, ids, eps):
            self.assertEqual((r, gate, reduced, weight, shift, scale, ids, eps),
                             (3, 4, 6, 7, 8, 9, 'ids', 1e-5))
            return 10, 11

        def pipeline(a, residual, ids, compute, pg, mode, chunks):
            self.assertEqual((pg, mode, chunks), ('tp', 'dual', 4))
            x, local = compute(6, residual, ids)
            return x, 2*local

        block = Attr(attn=Attr(out_proj=Row()), mlp=MLP(), norm2=Attr(weight=7, variance_epsilon=1e-5))
        fake = {'e78_pipeline': Attr(pipeline=pipeline),
                'vllm.distributed': Attr(get_tp_group=lambda: Attr(device_group='tp')),
                'vllm_omni.lora.layers.row_parallel_linear': Attr(OmniRowParallelLinearWithLoRA=Row)}
        scope = dict(torch=Attr(compiler=Attr(disable=lambda f: f)), indexed_gate_rms_norm_scale_shift=gate)
        args = (block, Attr(shape=(19904, 5376)), 3, 'ids', 4, 8, 9)
        with patch.dict(sys.modules, fake), patch.object(os, 'write') as log:
            exec(overlay.HELPER % ('dual', 4), scope)
            call = scope['_e78_forward']
            scope['_e78_calls'] = 198
            self.assertEqual(call(*args), (10, 110))
            log.assert_not_called()
            self.assertEqual(call(*args), (10, 110))
            log.assert_called_once_with(1, f'E78_TP pid={os.getpid()} calls=200 tokens=19904\n'.encode())
            block.mlp.fc2.base_layer.reduce_results = True
            with self.assertRaisesRegex(RuntimeError, 'projection'):
                call(*args)
            block.mlp.fc2.base_layer.reduce_results = False
            block.mlp.fc1._diffusion_lora_active_slices = (True, False)
            with self.assertRaisesRegex(RuntimeError, 'FC1'):
                call(*args)

    @unittest.skipUnless(overlay.LIB.exists(), 'requires the pinned H3 source tree')
    def test_pinned_sources_and_per_worker_receipts(self):
        source = overlay.compile_patch.SOURCE.read_bytes()
        native = overlay.files('A-default')
        self.assertEqual(native['minimax_h3_blocks.py'], source+overlay.RECEIPT.encode())
        self.assertNotIn('e78_pipeline.py', native)
        with patch.dict(overlay.PINS, {'vllm.lora.layers.row_parallel_linear': 'stale'}):
            with self.assertRaisesRegex(ValueError, 'unverified'):
                overlay.files('A-dual4')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/'A-dual4'
            root.mkdir()
            env = dict(H3_PARTITION='FrameTurbo4', CUDA_VISIBLE_DEVICES='0,3,1,4',
                       H3_GPU_GROUP='numa0', H3_FRAME4_MODE='default')
            with patch.object(overlay, 'require_research'):
                overlay.configure(root, env)
            path = Path(env['PYTHONPATH'])
            pids = [7, 8, 9, 10]
            (root/'rank.json').write_text(json.dumps(dict(workers=[dict(pid=p) for p in pids])))
            for stem in ('minimax_h3_blocks', 'e78_pipeline'):
                digest = sha256((path/f'{stem}.py').read_bytes()).hexdigest()
                for pid in pids:
                    (path/f'{stem}.{pid}.sha256').write_text(digest)
            self.assertEqual(len(overlay.verify(root)), 64)
            (path/'e78_pipeline.9.sha256').unlink()
            with self.assertRaisesRegex(ValueError, 'receipt'):
                overlay.verify(root)
            (path/'sitecustomize.py').write_text('modified')
            with self.assertRaisesRegex(ValueError, 'source'):
                overlay.verify(root)
