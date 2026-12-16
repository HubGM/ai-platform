"""Small runtime checks; run only after the exclusive GPU stability suite ends."""
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import sys

ROOT = Path(os.environ['AI_PLATFORM_ROOT'])
import torch


def main():
    versions = {name: metadata.version(name) for name in
                ['torch', 'vllm', 'vllm-omni', 'transformers', 'diffusers', 'huggingface-hub']}
    result = {'python': sys.version, 'versions': versions, 'torch_cuda': torch.version.cuda,
              'torch_nccl': torch.cuda.nccl.version(), 'gpus': []}
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    from vllm import _custom_ops as ops
    from torch.nn.attention import sdpa_kernel, SDPBackend
    for device in range(torch.cuda.device_count()):
        with torch.cuda.device(device):
            torch.manual_seed(100 + device)
            a = torch.randn(256, 256, device='cuda', dtype=torch.bfloat16)
            b = torch.randn(256, 256, device='cuda', dtype=torch.bfloat16)
            c = a @ b
            reference = (a.cpu().float() @ b.cpu().float()).bfloat16().float()
            torch.testing.assert_close(c.float().cpu(), reference, atol=0.15, rtol=0.025)
            x = torch.randn(32, 256, device='cuda', dtype=torch.bfloat16)
            weight = torch.ones(256, device='cuda', dtype=torch.bfloat16)
            output = torch.empty_like(x)
            ops.rms_norm(output, x, weight, 1e-6)
            expected = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
            torch.testing.assert_close(output, expected, atol=0.025, rtol=0.025)
            q = torch.randn(1, 8, 128, 64, device='cuda', dtype=torch.bfloat16)
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                attention = torch.nn.functional.scaled_dot_product_attention(q, q, q)
            assert bool(torch.isfinite(attention).all())
            torch.cuda.synchronize()
            result['gpus'].append({'device': device, 'name': torch.cuda.get_device_name(device),
                                   'capability': torch.cuda.get_device_capability(device),
                                   'bf16_matmul': 'PASS', 'vllm_rms_norm': 'PASS',
                                   'cudnn_attention': 'PASS'})
            print('GPU_RUNTIME_PASS', device, flush=True)
            del a, b, c, x, weight, output, expected, q, attention
            torch.cuda.empty_cache()
    result['status'] = 'PASS'
    (ROOT / 'logs/setup/runtime-smoke.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        (ROOT / 'logs/setup/runtime-smoke.json').write_text(json.dumps(
            {'status': 'FAIL', 'error_type': type(exc).__name__, 'error': str(exc)}, indent=2))
        raise
