"""No torch, CUDA, model, network or service access."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import attention_probe as probe


class AttentionProbeTests(unittest.TestCase):
    def test_cli_and_shape(self):
        args = probe.arguments(['--gpu','0'])
        self.assertEqual(probe.SHAPE, (1,39808,14,128))
        self.assertEqual((args.warmup,args.iters,args.padding),(3,10,[31,4]))
        for argv in [[],['--gpu','1'],['--gpu','0','--padding','0'],['--gpu','0','--padding','64'],
                     ['--gpu','0','--timeout','0'],['--gpu','0','--iters','1'],
                     ['--gpu','0','--padding','31','31']]:
            with self.subTest(argv=argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                probe.arguments(argv)

    def test_isolation(self):
        env = probe.environment(dict(CUDA_VISIBLE_DEVICES='5,8,6,9',NCCL_BUFFSIZE='1048576',
                                     VLLM_API_KEY='mock',CUDA_LAUNCH_BLOCKING='1'),0)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'0')
        self.assertEqual(env['CUDA_DEVICE_ORDER'],'PCI_BUS_ID')
        self.assertEqual(env['FLASHINFER_NO_DOWNLOAD'],'1')
        self.assertTrue(Path(env['FLASHINFER_WORKSPACE_BASE']).is_relative_to(probe.ROOT))
        self.assertFalse({'VLLM_API_KEY','NCCL_BUFFSIZE','CUDA_LAUNCH_BLOCKING'} & env.keys())
        with self.assertRaises(ValueError):
            probe.environment({},1)

    def test_dispatch_requires_actual_exclusive_kernel(self):
        cu,fi = probe.BACKENDS
        a = 'cudnn_generated_fort_native_sdpa_sm120_flash_fprop'
        b = 'void flashinfer::BatchPrefillWithRaggedKVCacheKernel<Traits<(flashinfer::MaskMode)0, 128u>>()'
        masked = b.replace(')0,',')2,')
        probe.verify_backend(cu,[a],0)
        probe.verify_backend(fi,[b],0)
        probe.verify_backend(fi,[masked],31)
        probe.verify_backend(probe.PREFIX,[b],31)
        for name,kernel,pad in [(probe.PREFIX,masked,4),(fi,masked,0),(fi,b,4)]:
            with self.assertRaisesRegex(ValueError,'mask mode'):
                probe.verify_backend(name,[kernel],pad)
        for name,bad in [(cu,[b]),(fi,[a]),(fi,[a,b]),(cu,[]),(fi,['vllm_omni::flashinfer_attention'])]:
            with self.subTest(name=name,bad=bad), self.assertRaisesRegex(ValueError,'cannot verify'):
                probe.verify_backend(name,bad,0)

    def test_order_balances_three_implementations(self):
        names = (*probe.BACKENDS, probe.PREFIX)
        self.assertEqual(len({probe.trial_order(names,i) for i in range(6)}),6)
        self.assertEqual(probe.trial_order(probe.BACKENDS,1),probe.BACKENDS[::-1])

    def test_prefix_retains_query_and_slices_only_keys_and_values(self):
        op = Mock()
        q,k,v = [unittest.mock.MagicMock() for _ in range(3)]
        probe.prefix_call(op,(q,k,v),39777)
        q.__getitem__.assert_not_called()
        for tensor in (k,v):
            tensor.__getitem__.assert_called_once_with((slice(None),slice(39777)))
        op.forward_cuda.assert_called_once_with(q,k.__getitem__.return_value,v.__getitem__.return_value,None)

    def test_probe_link_is_private_and_refuses_wrong_target(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            lib = root/'cu13/lib'
            lib.mkdir(parents=True)
            (lib/'libcudart.so.13').touch()
            for _ in range(2):
                self.assertEqual(probe.linker_path(root, root/'cu13'),str(root/'link'))
            self.assertFalse((lib/'libcudart.so').exists())
            link = root/'link/libcudart.so'
            link.unlink()
            link.symlink_to(root/'other')
            with self.assertRaisesRegex(ValueError,'unexpected libcudart link'):
                probe.linker_path(root,root/'cu13')

    def test_busy_preflight_blocks_worker(self):
        with (patch.object(probe,'check'), patch.object(sys,'argv',['probe','--gpu','0']),
              patch.object(probe.os,'umask'), patch.object(probe.fcntl,'flock') as lock,
              patch.object(Path,'open',unittest.mock.mock_open()),
              patch.object(probe.subprocess,'run',side_effect=subprocess.CalledProcessError(1,'busy')) as pre,
              patch.object(probe.subprocess,'Popen') as worker,
              self.assertRaises(subprocess.CalledProcessError)):
            probe.main()
        worker.assert_not_called()
        self.assertGreaterEqual(lock.call_count,2)
        self.assertEqual(pre.call_args.args[0][-2:],['--gpus','0'])
        self.assertEqual(pre.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'],'0')

    def test_timing_and_incremental_peak(self):
        torch, start, end, op = Mock(), Mock(), Mock(), Mock()
        torch.cuda.memory_allocated.return_value = 160*probe.MIB
        torch.cuda.max_memory_allocated.return_value = 260*probe.MIB
        start.elapsed_time.return_value = 12.3
        with patch.object(probe.time, 'perf_counter', side_effect=[0.0, 0.015]):
            row = probe.timed(torch, op, (start, end))
        self.assertEqual(row, dict(cuda_ms=12.3, wall_ms=15.0, peak_extra_mib=100, peak_total_mib=260))
        op.assert_called_once_with()
        end.synchronize.assert_called_once_with()
        start.elapsed_time.assert_called_once_with(end)


if __name__=='__main__':
    unittest.main()
