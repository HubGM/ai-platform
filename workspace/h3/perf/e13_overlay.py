"""Process-private FL2VA service adapter. Worker decisions use real request IDs."""
import hashlib
import json
from pathlib import Path
import re

import e9_overlay as base
import e11_cache

HERE = Path(__file__).resolve().parent
PIPE = 'vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3'
PINS = {
    **base.PINS,
    PIPE: 'ed795b79211c6a9c5c8d40c68aa3203411a976a72371343a09e96ac58feb2e83',
    'vllm_omni.diffusion.worker.request_batch': '91ec9b5956142f2725d42318aa35236c78d9b04a50559303f3a69cffc1b8ebd4',
    'vllm_omni.diffusion.cancellation': 'b40bd28caa3eeed123a0730f303c4ab8d71987b73fbe75185e7a0b909ab475dc',
    'vllm_omni.diffusion.worker.diffusion_model_runner': '11199c399c639d210112b3894546ce2120cc672748087d4700fedd105372ea47',
}

LOADER = """import importlib.util
from pathlib import Path
import sys

class ServiceFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in %r:
            name = fullname.rsplit('.', 1)[-1] + '.py'
            return importlib.util.spec_from_file_location(fullname, Path(__file__).with_name(name))

sys.meta_path.insert(0, ServiceFinder())
""" % ((PIPE, base.BLOCK),)

FORWARD = '    def forward(self, request: DiffusionRequestBatch) -> DiffusionOutput:\n'
SCOPE = """        with _e13.request_scope(request):
            return self._e13_forward_request(request)

    def _e13_forward_request(self, request: DiffusionRequestBatch) -> DiffusionOutput:
"""

HELPER = '''
import e13_runtime as _e13

@torch.compiler.disable
def _e13_forward(block, a, residual, indices, gate, shift, scale, gate_mlp):
    from vllm.distributed import get_tp_group
    from vllm_omni.lora.layers.row_parallel_linear import OmniRowParallelLinearWithLoRA
    for row in (block.attn.out_proj, block.mlp.fc2):
        if (not isinstance(row, OmniRowParallelLinearWithLoRA) or row.base_layer.reduce_results
                or row._diffusion_lora_active_slices != (True,)):
            raise RuntimeError("unexpected FrameTurbo4 projection or reduction")
    if getattr(block.mlp.fc1, "_diffusion_lora_active_slices", None) != (True, True):
        raise RuntimeError("expected both FrameTurbo4 FC1 slices")

    def compute(reduced, r, ids):
        x, h = indexed_gate_rms_norm_scale_shift(
            r, gate, reduced, block.norm2.weight, shift, scale, ids, block.norm2.variance_epsilon)
        return x, block.mlp(h)

    return _e13.dispatch(block.layer_index, a, residual, indices, compute, get_tp_group().device_group, gate_mlp)
'''

CALL = '''
        if (num_requests != 1 or reference_kv_state is not None
                or reference_kv_compact or vdn_window is not None or self.attn.vdn is not None):
            raise RuntimeError("E13 expects one FL2VA request")
        return _e13_forward(self, h, residual, combined_indices, gate_msa, shift_mlp, scale_mlp, gate_mlp)
'''


def pipeline(src):
    start = '        denoise_kwargs = self._denoise_kwargs(context)\n        num_outputs = context["num_outputs"]\n'
    if src.count(FORWARD) != 1 or src.count(start) != 1:
        raise ValueError('unexpected FL2VA request source')
    src = src.replace(FORWARD, FORWARD + SCOPE)
    src = src.replace(start, '        _e13.bind(context, len(self.transformer.blocks))\n' + start)
    return src + '\nimport e13_runtime as _e13\n'


def blocks(src):
    init = '        self.adaln_proj = MiniMaxH3AdalnProj('
    middle = '        x, h = indexed_gate_rms_norm_scale_shift('
    end = '        return indexed_gate(residual, gate_mlp, h, combined_indices)'
    if any(src.count(anchor) != 1 for anchor in (init, middle, end)):
        raise ValueError('unexpected E13 block source')
    src = src.replace(init, base.INIT + init)
    return src[:src.index(middle)] + CALL + src[src.index(end)+len(end):] + HELPER


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate policy field')
    return obj


def files(folder):
    if folder.name != 'A-service':
        raise ValueError('expected A-service')
    table = json.loads((folder/'policy.json').read_text(), object_pairs_hook=_unique)
    if not isinstance(table, dict) or any(str(int(k)) != k for k in table):
        raise ValueError('unexpected policy format')
    entries = {int(k): v for k, v in table.items()}
    if entries:
        e11_cache._document('0'*64, entries)
    if any(n > 19904 or (v['chunks'] > 1 and v['median_ms'] > .99*v['baseline_ms']) for n,v in entries.items()):
        raise ValueError('unqualified E11 policy')
    frozen = {n: (v['chunks'], v['reuse']) for n, v in entries.items()}
    payload = {'sitecustomize.py': LOADER.encode()}
    for module, expected in PINS.items():
        data = (base.LIB/(module.replace('.', '/')+'.py')).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('unverified E13 source '+module)
        if module in (PIPE, base.BLOCK):
            code = pipeline(data.decode()) if module == PIPE else blocks(data.decode())
            payload[module.rsplit('.', 1)[-1]+'.py'] = (code+base.RECEIPT).encode()
    for name in ('e11_pipeline.py', 'e13_runtime.py'):
        code = (HERE/name).read_text()
        if name == 'e13_runtime.py':
            code += f'\nTABLE = MappingProxyType({frozen!r})\n'
        payload[name] = (code+base.RECEIPT).encode()
    if (folder/'sp.json').exists():
        import e13_sp
        e13_sp.enhance(folder,payload)
    for name, data in payload.items():
        compile(data, name, 'exec')
    return payload


PICK = re.compile(r'E13_PICK pid=(\d+) rid=([0-9a-f]{16}) tokens=(\d+) chunks=([1248]) reuse=([01]) hit=([01])(?=E13_|\b)')
END = re.compile(r'E13_END pid=(\d+) rid=([0-9a-f]{16}) calls=(\d+) status=(ok|cancel|error)(?=E13_|\b)')


def receipts(block, pids):
    """Verify four real-worker decisions from one completed request block."""
    return _verify(block, pids, 'ok')


def cancelled_receipts(block, pids):
    """Require an actual cooperative abort during denoising, beyond HTTP deletion."""
    return _verify(block, pids, 'cancel')


def _verify(block, pids, status):
    picks, ends = PICK.findall(block), END.findall(block)
    workers = set(pids)
    if (len(workers) != 4 or len(picks) != 4 or len(ends) != 4
            or block.count('E13_PICK') != 4 or block.count('E13_END') != 4
            or {int(p[0]) for p in picks} != workers or {int(p[0]) for p in ends} != workers
            or len({p[1:] for p in picks}) != 1 or len({p[1:] for p in ends}) != 1):
        raise ValueError('incomplete or inconsistent E13 receipts')
    _, rid, n, chunks, reuse, hit = picks[0]
    n, chunks, reuse, hit = int(n), int(chunks), bool(int(reuse)), bool(int(hit))
    calls = int(ends[0][2])
    if (rid != ends[0][1] or ends[0][3] != status or not 32 <= n <= 65536 or n % 32
            or (calls != 50*4 if status == 'ok' else not 0 <= calls < 50*4)
            or (chunks > 1 and not hit) or (chunks == 1 and reuse)):
        raise ValueError('invalid E13 request or decision')
    return dict(rid=rid, calls=calls, tokens_per_rank=n, chunks=chunks, reuse=reuse, hit=hit)
