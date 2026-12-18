"""Offline evidence and schedule checks for the E12 SP overlay."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import e9_overlay
import e12_overlay as overlay

MODES = ['native','serial_3','overlap_3']


def fixture(path):
    path.mkdir()
    (path/'heads.json').write_text(json.dumps(MODES))
    (path/'schedule.json').write_text(json.dumps(['tuned']*3))
    (path/'policy.json').write_text(json.dumps({19904:dict(chunks=4,reuse=True,median_ms=36.,baseline_ms=54.)}))


class OverlayTests(unittest.TestCase):
    def test_frozen_payload(self):
        with TemporaryDirectory() as directory:
            p = Path(directory)/'A-heads'
            fixture(p)
            files = e9_overlay.files(p)
            self.assertEqual(set(files), {'sitecustomize.py','minimax_h3_blocks.py','e11_pipeline.py',
                                          'e11_dispatch.py','e12_sp.py'})
            text = files['minimax_h3_blocks.py'].decode()
            self.assertIn('self.attn._e12_main = self.layer_index', text)
            self.assertIn('if hasattr(self, "_e12_main"):', text)
            self.assertIn("('overlap_3', 3, True)", text)
            self.assertIn('return self.attention(', text)
            self.assertIn('from e11_dispatch import dispatch',text)
            self.assertIn('_e78_receipt()', files['e12_sp.py'].decode())
            for modes in (['native'], ['native','serial_0','overlap_0'], ['native','overlap_14','serial_14'],
                          ['native',{},'serial_3'], MODES+['serial_3']):
                (p/'heads.json').write_text(json.dumps(modes))
                with self.assertRaises(ValueError):
                    e9_overlay.files(p)
            fixture_mode = p/'heads.json'
            fixture_mode.write_text(json.dumps(MODES))
            (p/'schedule.json').write_text(json.dumps(['toggle']*3))
            with self.assertRaises(ValueError):
                e9_overlay.files(p)

    def test_receipts(self):
        pids = [10,11,12,13]
        block = ''.join(f'E12_{event} pid={p} seq=2 calls={calls} valid=39777 mode=overlap_3'
                        for event,calls in [('PICK',200),('DONE',400)] for p in pids)
        self.assertEqual(overlay.receipts(block,pids,'overlap_3',2),39777)
        for bad in (block+'E12_PICK', block[:-6], block.replace('39777','39804',1),
                    block.replace('pid=11','pid=12'), block.replace('400','401'),
                    block.replace('overlap','serial'),block.replace('39777','39808')):
            with self.assertRaises(ValueError):
                overlay.receipts(bad,pids,'overlap_3',2)

    def test_native_and_async_only_after_agreement(self):
        import torch
        import torch.distributed as dist
        group = object()
        strategy = SimpleNamespace(name='ulysses', _ulysses_pg=group, _ulysses_a2a_permute=False,
                                   _scatter_idx=2, _gather_idx=1, _use_sync=False)
        impl = SimpleNamespace(causal=False, softmax_scale=128**-0.5)
        backend = SimpleNamespace(get_name=lambda:'CUDNN_ATTN')
        layer = MagicMock(attention=impl, _scheduler_paged_kv=False, _kv_cache_dtype=None, _schedule_configured=False)
        layer._get_active_parallel_strategy.return_value = strategy
        layer.effective_attention.return_value = (impl,backend,None)
        layer.is_paged_kv_active.return_value = False
        module = SimpleNamespace(_e12_main=0, _prefix='blocks.0.attn', attention=layer)
        tensor = MagicMock(device='cpu',is_cuda=True)
        q = SimpleNamespace(device='cpu',dtype=torch.bfloat16,shape=(1,19904,28,128),stride=lambda i:1,
                            squeeze=lambda i:'success')
        tensor.unsqueeze.return_value = q
        tensor.dtype = torch.bfloat16
        layer.return_value = q
        ns = dict(torch=torch, _e9_calls=0, _e12_schedule=tuple((m,*overlay.MODES[m]) for m in MODES),
                  _e12_valid=overlay.VALID)
        exec(overlay.HELPER,ns)
        ns['_e12_attention'] = MagicMock(return_value=q)
        states = SimpleNamespace(get_sp_group=lambda:SimpleNamespace(ulysses_group=group))
        context = SimpleNamespace(get_ulysses_mode=lambda **kw:'strict')
        self.enterContext(patch.dict(sys.modules, {
            'vllm_omni.diffusion.distributed.parallel_state':states, 'vllm_omni.diffusion.forward_context':context}))
        for name,result in [('get_world_size',4),('get_rank',0),('get_process_group_ranks',[0,2])]:
            self.enterContext(patch.object(dist,name,return_value=result))
        self.enterContext(torch.no_grad())
        write = self.enterContext(patch('os.write'))
        vote = self.enterContext(patch.object(dist, 'all_gather_into_tensor',
                                  side_effect=lambda dst,src:dst.copy_(src.repeat(4))))
        forward = ns['_e12_forward']
        for i in range(600):
            ns['_e9_calls'] = i
            module._e12_main = i%50
            module._prefix = f'blocks.{i%50}.attn'
            self.assertEqual(forward(module,tensor,tensor,tensor,None,39777),'success')
        self.assertEqual(vote.call_count,3)
        self.assertEqual(layer.call_count,200)
        fast = ns['_e12_attention']
        self.assertEqual(fast.call_count,400)
        self.assertFalse(fast.call_args_list[0].args[-2])
        self.assertTrue(fast.call_args_list[-1].args[-2])
        self.assertEqual(write.call_count,6)
        ns['_e9_calls'] = ns['_e12_calls'] = module._e12_main = 0
        module._prefix = 'blocks.0.attn'
        vote.side_effect=lambda dst,src:dst.zero_()
        with self.assertRaisesRegex(RuntimeError, 'invalid E12 split'):
            forward(module,tensor,tensor,tensor,None,39777)
        self.assertEqual(layer.call_count,200)
