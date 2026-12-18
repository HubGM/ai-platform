"""CPU-only checks. No checkpoint, CUDA context, network or service required."""
from contextlib import redirect_stderr
import csv
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import fp8_probe as probe


def sample():
    trials = [dict(cuda_ms=1.,wall_ms=1.5,peak_extra_mib=10.) for _ in range(6)]
    modes = {name:dict(trials=trials,relative_l2=0.,cosine=1.,finite=True,kernels=kernels)
             for name,kernels in zip(probe.MODES,[
                 ['cutlass_bf16_gemm'], ['xmma_gemm_e4m3'],
                 ['dynamic_scaled_fp8_quant','xmma_gemm_e4m3']])}
    cases = [dict(block=b,projection=p,m=probe.M,k=k,n=n,seed=1,modes=modes)
             for b in probe.BLOCKS for p,(k,n) in probe.SHAPES.items()]
    return dict(status='verified',uuid='GPU-private',settings=dict(iters=6),cases=cases)


def cutlass_sample():
    report = sample()
    report['settings'].update(backend='cutlass',sp=1)
    gemm = 'void cutlass::device_kernel<enable_sm120_family<cutlass::gemm::GemmUniversal<cutlass::float_e4m3_t>>>'
    quant = 'triton_red_fused__to_copy_abs_amax_clamp_cutlass_scaled_mm_mul_reciprocal_unsqueeze_0'
    for c in report['cases']:
        c['m'] = 39808
        c['modes']['fp8_mm']['kernels'] = [gemm]
        c['modes']['fp8_dynamic']['kernels'] = [gemm,quant]
    return report


class FP8Tests(unittest.TestCase):
    def test_device_isolation(self):
        parent = dict(CUDA_VISIBLE_DEVICES='0,3,1,4', NCCL_ALGO='Ring', VLLM_API_KEY='ignored')
        env = probe.isolated_environment(parent, 1)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '1')
        self.assertEqual(env['CUDA_DEVICE_ORDER'], 'PCI_BUS_ID')
        self.assertNotIn('VLLM_API_KEY', env)
        self.assertNotIn('NCCL_ALGO', env)
        self.assertEqual(parent['CUDA_VISIBLE_DEVICES'], '0,3,1,4')
        with self.assertRaises(ValueError):
            probe.isolated_environment(parent, '1,3')

    def test_limits(self):
        for gpu in ('1','3'):
            args = probe.arguments(['--gpu',gpu])
            self.assertEqual((args.gpu,args.backend,args.sp),(int(gpu),'torch',2))
        args = probe.arguments(['--gpu','3','--backend','cutlass','--sp','1'])
        self.assertEqual((args.backend,args.sp),('cutlass',1))
        for argv in ([], ['--gpu','0'], ['--gpu','5'], ['--gpu','1,3'],
                     ['--gpu','1','--sp','4'], ['--gpu','1','--backend','auto'],
                     ['--gpu','1','--iters','7'], ['--gpu','3','--warmup','0'],
                     ['--gpu','3','--timeout','901']):
            with self.subTest(argv=argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                probe.arguments(argv)
        self.assertEqual(probe.M,19904)
        self.assertEqual(probe.BLOCKS,(0,24,49))
        self.assertEqual(probe.SHAPES,{'attn.qkv_proj':(5376,10752),'attn.out_proj':(3584,5376),
                                       'mlp.fc1':(5376,14336),'mlp.fc2':(7168,5376)})

    @unittest.skipUnless(find_spec('torch'),'requires CPU torch tensors')
    def test_rank_zero_and_error(self):
        import torch
        w = torch.arange(24,device='cpu').view(12,2)
        qkv = probe.shard(w,'attn.qkv_proj',heads=4,dim=1)
        self.assertEqual(qkv.tolist(),w[[0,3,1,4,2,5]].tolist())
        self.assertEqual(probe.shard(w,'mlp.fc1').tolist(),w[[0,1,2,6,7,8]].tolist())
        for name in ('attn.out_proj','mlp.fc2'):
            self.assertEqual(probe.shard(w,name).tolist(),w[:,:1].tolist())
        ref = torch.tensor([3.,4.],device='cpu',dtype=torch.bfloat16)
        result = probe.errors(torch,ref,-ref)
        self.assertEqual((result['relative_l2'],result['cosine']),(2.,-1.))
        with self.assertRaises(ValueError):
            probe.errors(torch,ref,ref*float('nan'))

    def test_dispatch(self):
        modes = sample()['cases'][0]['modes']
        probe.verify_kernels(modes)
        for kernels in (['xmma_gemm_e4m3'], ['dynamic_quant','cutlass_bf16_gemm'], []):
            modes['fp8_dynamic']['kernels'] = kernels
            with self.assertRaises(ValueError):
                probe.verify_kernels(modes)

    def test_cutlass_dispatch(self):
        modes = cutlass_sample()['cases'][0]['modes']
        probe.verify_kernels(modes,'cutlass')
        with self.assertRaises(ValueError):
            probe.verify_kernels(modes,'torch')
        gemm,quant = modes['fp8_dynamic']['kernels']
        for f,d in (([gemm],[gemm]),([gemm],[gemm,'scaled_fp8_quant']),
                    (['nvjet_sm120_qqtst_mma_'],['nvjet_sm120_qqtst_mma_',quant]),
                    ([quant],[quant]),([gemm],['cutlass_bf16_gemm',quant])):
            modes['fp8_mm']['kernels'] = f
            modes['fp8_dynamic']['kernels'] = d
            with self.assertRaises(ValueError):
                probe.verify_kernels(modes,'cutlass')

    @unittest.skipUnless(find_spec('torch'),'requires CPU torch tensors')
    def test_cutlass_call_contract(self):
        import torch
        # Stub all vLLM entry points. Inputs stay on CPU and no compiler is invoked.
        w = torch.ones((32,16),device='cpu',dtype=torch.bfloat16)
        x = torch.ones((8,16),device='cpu',dtype=torch.bfloat16)
        full_amax = torch.tensor([7.],device='cpu',dtype=torch.bfloat16)
        scale = full_amax.float()/448
        quant = Mock(return_value=(w.to(torch.float8_e4m3fn),scale))
        kernel = Mock()
        kernel.quant_fp8.return_value = (x.to(torch.float8_e4m3fn),x[:,:1].float())
        factory = Mock(return_value=kernel)
        modules = {
            'vllm.model_executor.kernels.linear.scaled_mm': SimpleNamespace(
                CutlassFP8ScaledMMLinearKernel=factory,FP8ScaledMMLinearLayerConfig=SimpleNamespace),
            'vllm.model_executor.layers.quantization.online.fp8': SimpleNamespace(
                Fp8PerTensorOnlineLinearMethod=SimpleNamespace(activation_quant_key='token'),
                _fp8_scale=Mock(return_value=scale)),
            'vllm.model_executor.layers.quantization.utils.quant_utils': SimpleNamespace(
                kFp8DynamicTokenSym='token',kFp8StaticTensorSym='tensor')}
        with patch.dict(sys.modules,modules), patch.object(torch,'compile',side_effect=lambda f,**kw:f):
            mm,dynamic = probe.cutlass_calls(torch,quant,w,x,full_amax)
            quant.assert_called_once_with(w,scale=scale)
            self.assertEqual(factory.call_args.args[0].activation_quant_key,'token')
            mm()
            inputs = kernel.apply_scaled_mm.call_args.kwargs
            self.assertEqual(inputs['B'].shape,(16,32))
            self.assertEqual(inputs['As'].shape,(8,1))
            self.assertEqual(inputs['output_shape'],[8,32])
            self.assertIs(inputs['Bs'],scale)
            kernel.apply_weights.assert_not_called()
            dynamic()
            self.assertIs(kernel.apply_weights.call_args.args[1],x)
            kernel.quant_fp8.return_value = (x.to(torch.float8_e4m3fn),scale)
            with self.assertRaisesRegex(ValueError,'scales'):
                probe.cutlass_calls(torch,quant,w,x,full_amax)

    def test_nvjet_dispatch(self):
        modes = sample()['cases'][0]['modes']
        kernel = 'nvjet_sm120_qqtst_mma_64x128x64_8_32x64x64_tmaAB_bz_TNNN'
        modes['fp8_mm']['kernels'] = [kernel]
        modes['fp8_dynamic']['kernels'] = [kernel, 'Memset (Device)',
                                         'void vllm::scaled_fp8_quant_kernel_strided_dynamic']
        probe.verify_kernels(modes)
        for name in ('fp8_mm','fp8_dynamic'):
            modes[name]['kernels'][0] = kernel.replace('qq','xx')
        with self.assertRaises(ValueError):
            probe.verify_kernels(modes)

    def test_public_trials(self):
        with TemporaryDirectory() as temp:
            report = sample()
            folder = Path(temp)
            probe.export_trials(folder,report)
            content = (folder/'trials.csv').read_bytes()
            self.assertNotIn(b'\r',content)
            self.assertNotIn(b'GPU-private',content)
            self.assertNotIn(b'xmma',content)
            rows = list(csv.DictReader(StringIO(content.decode())))
            self.assertEqual(len(rows),3*4*6*3)
            self.assertEqual({r['backend'] for r in rows},{'torch'})
            orders = {tuple(r['mode'] for r in rows[i:i+3]) for i in range(0,18,3)}
            self.assertEqual(len(orders),6)

    def test_cutlass_public_trials(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            report = cutlass_sample()
            report['settings']['sp'] = 2
            with self.assertRaises(ValueError):
                probe.export_trials(folder,report)
            report['settings']['sp'] = 1
            probe.export_trials(folder,report)
            fields = ('backend','sp','m','weight_scale','activation_scale')
            rows = csv.DictReader((folder/'trials.csv').read_text().splitlines())
            self.assertEqual({tuple(r[k] for k in fields) for r in rows},
                             {('cutlass','1','39808','tp_tensor','per_token')})

    def test_refuses_incomplete_results(self):
        with TemporaryDirectory() as temp:
            report = sample()
            report['cases'].pop()
            with self.assertRaises(ValueError):
                probe.export_trials(Path(temp),report)
            report = sample()
            report['cases'][0]['modes']['fp8_dynamic']['finite'] = False
            with self.assertRaises(ValueError):
                probe.export_trials(Path(temp),report)
            self.assertFalse((Path(temp)/'trials.csv').exists())


if __name__ == '__main__':
    unittest.main()
