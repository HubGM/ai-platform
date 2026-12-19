"""Process-private E9 H3 block adapter. The installed packages are never modified."""
import hashlib
import json
from pathlib import Path

import compile_patch
from tp_overlay import BLOCK, LIB, PINS as TP_PINS, RECEIPT, require_research

HERE = Path(__file__).resolve().parent
PINS = {
    **TP_PINS,
    'vllm.distributed.communication_op': '3c3f8ac60db38ece891d39dc1e2f6f1947ad438685893d2e5777d072320bd1b8',
    'vllm.distributed.parallel_state': 'a094031541d0d108cc35f5748ed5e079008198d63a2ae58001a60c31f8c5b123',
}
MODES = ('moved', 'torch', 'serial4', 'single4', 'dual4')


def schedule(folder):
    """Embed a validated snapshot in the worker module to avoid live reads across ranks."""
    if folder.name in ('A-default', 'A-boundary', 'A-service'):
        return None
    if folder.name == 'A-adaptive':
        modes = json.loads((folder/'schedule.json').read_text())
        if not isinstance(modes, list) or not modes or any(m != 'auto' for m in modes):
            raise ValueError('expected only adaptive requests')
        return tuple(modes)
    if folder.name in ('A-buffer', 'A-heads'):
        modes = json.loads((folder/'schedule.json').read_text())
        if not isinstance(modes, list) or not modes or any(m not in ('tuned', 'toggle') for m in modes):
            raise ValueError('invalid E11 schedule')
        return tuple(modes)
    if folder.name != 'A-sweep':
        raise ValueError('unexpected E9 variant')
    modes = json.loads((folder/'schedule.json').read_text())
    if not isinstance(modes, list) or not modes or any(m not in MODES for m in modes):
        raise ValueError('expected a nonempty E9 schedule of supported modes')
    return tuple(modes)


def files(folder):
    if folder.name == 'A-service':
        if (folder/'e15.json').exists():
            import e15_overlay
            return e15_overlay.files(folder)
        import e13_overlay
        return e13_overlay.files(folder)
    modes = schedule(folder)
    payload = {'sitecustomize.py': compile_patch.LOADER.encode()}
    for name, expected in PINS.items():
        raw = (LIB/(name.replace('.', '/')+'.py')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError('unverified E9 source '+name)
        if name == BLOCK:
            text = raw.decode()
            if folder.name != 'A-default':
                text = blocks(text, modes)
            if folder.name in ('A-buffer', 'A-heads'):
                text = buffered(text, folder, payload)
                if folder.name == 'A-heads':
                    import e12_overlay
                    text = e12_overlay.enhance(text, folder, payload)
            elif modes is not None:
                payload['e9_pipeline.py'] = (HERE/'e9_pipeline.py').read_bytes() + RECEIPT.encode()
            if folder.name == 'A-adaptive':
                table = json.loads((folder/'policy.json').read_text())
                if table != {'19904': 4, '17344': 2, '17376': 2}:
                    raise ValueError('unexpected E10 trial table')
                frozen = {int(n): int(chunks) for n, chunks in table.items()}
                payload['e10_policy.py'] = ((HERE/'e10_policy.py').read_bytes()
                                             + f'\nTABLE = {frozen!r}\n'.encode() + RECEIPT.encode())
                text = text.replace('from e9_pipeline import pipeline as _e9_pipeline',
                                    'import e9_pipeline\n    from e10_policy import adaptive as _e9_pipeline')
                text = text.replace('get_tp_group().device_group, mode)',
                                    'get_tp_group().device_group, mode, _e9_calls)')
            payload['minimax_h3_blocks.py'] = (text+RECEIPT).encode()
    for name, data in payload.items():
        compile(data, name, 'exec')
    return payload


def configure(folder, env):
    require_research()
    if (env.get('H3_PARTITION') != 'FrameTurbo4' or env.get('CUDA_VISIBLE_DEVICES') != '0,3,1,4'
            or env.get('H3_GPU_GROUP') != 'numa0' or env.get('H3_FRAME4_MODE') != 'default'):
        raise ValueError('E9 requires the default four-card FrameTurbo4 replay')
    payload = files(folder)
    path = folder/'e9-overlay'
    path.mkdir(mode=0o700)
    for name, data in payload.items():
        (path/name).write_bytes(data)
    env.update(PYTHONPATH=str(path), PYTHONDONTWRITEBYTECODE='1')


def verify(folder):
    path = folder/'e9-overlay'
    workers = json.loads((folder/'rank.json').read_text())['workers']
    pids = {w['pid'] for w in workers}
    if len(pids) != 4 or len(workers) != 4:
        raise ValueError('expected four E9 workers')
    digest = hashlib.sha256()
    for name, data in files(folder).items():
        if (path/name).read_bytes() != data:
            raise ValueError('unexpected E9 overlay source')
        digest.update(data)
        if name != 'sitecustomize.py':
            for pid in pids:
                receipt = path/f'{Path(name).stem}.{pid}.sha256'
                if not receipt.is_file() or receipt.read_text() != hashlib.sha256(data).hexdigest():
                    raise ValueError(f'invalid E9 import receipt {receipt}')
    return digest.hexdigest()


# Only the main DiT owns this constructor. The refiner shares projection
# classes with it and must retain both built-in row reductions.
INIT = '''
        if prefix != f"blocks.{layer_index}" or quant_config is not None:
            raise RuntimeError("E9 requires an unquantized FL2VA DiT")
        for row in (self.attn.out_proj, self.mlp.fc2):
            if not (row.tp_size == 2 and row.input_is_parallel and row.reduce_results and row.bias is None):
                raise RuntimeError("unexpected TP2 projection")
            row.reduce_results = False
'''
CALL = '''
        if (num_requests != 1 or reference_kv_state is not None
                or reference_kv_compact or vdn_window is not None or self.attn.vdn is not None):
            raise RuntimeError("E9 expects one FL2VA request")
        residual, h = _e9_forward(self, h, residual, combined_indices, gate_msa, shift_mlp, scale_mlp)
'''
HELPER = r'''
_e9_schedule = %r
if _e9_schedule is not None:
    from e9_pipeline import pipeline as _e9_pipeline
_e9_calls = 0

@torch.compiler.disable
def _e9_forward(block, a, residual, indices, gate, shift, scale):
    import os
    from vllm.distributed import get_tp_group
    from vllm_omni.lora.layers.row_parallel_linear import OmniRowParallelLinearWithLoRA
    global _e9_calls
    if block.layer_index != _e9_calls %% 50:
        raise RuntimeError("unexpected E9 layer order")
    native = _e9_schedule is None
    for row in (block.attn.out_proj, block.mlp.fc2):
        if (not isinstance(row, OmniRowParallelLinearWithLoRA) or row.base_layer.reduce_results != native
                or row._diffusion_lora_active_slices != (True,)):
            raise RuntimeError("unexpected FrameTurbo4 row projection or reduction")
    if getattr(block.mlp.fc1, "_diffusion_lora_active_slices", None) != (True, True):
        raise RuntimeError("expected both FrameTurbo4 FC1 slices")

    def compute(reduced, r, ids):
        x, h = indexed_gate_rms_norm_scale_shift(
            r, gate, reduced, block.norm2.weight, shift, scale, ids, block.norm2.variance_epsilon)
        return x, block.mlp(h)

    if native:
        mode = "boundary"
        result = compute(a, residual, indices)
    else:
        if _e9_calls // 200 >= len(_e9_schedule):
            raise RuntimeError("E9 request schedule exhausted")
        mode = _e9_schedule[_e9_calls // 200]
        result = _e9_pipeline(a, residual, indices, compute, get_tp_group().device_group, mode)
    _e9_calls += 1
    if _e9_calls %% 200 == 0:
        os.write(1, f"E9_TP pid={os.getpid()} calls={_e9_calls} tokens={a.shape[0]} mode={mode}\n".encode())
    return result
'''


def blocks(src, modes):
    init = '        self.adaln_proj = MiniMaxH3AdalnProj('
    middle = '        x, h = indexed_gate_rms_norm_scale_shift('
    end = '        return indexed_gate(residual, gate_mlp, h, combined_indices)'
    if any(src.count(anchor) != 1 for anchor in (init, middle, end)):
        raise ValueError('unexpected E9 block source')
    if modes is not None:
        src = src.replace(init, INIT + init)
    return src[:src.index(middle)] + CALL + src[src.index(end):] + HELPER % (modes,)


def buffered(text, folder, payload):
    # E11 computes the last indexed gate inside the pipeline, once per output row.
    from e11_cache import _document
    table = json.loads((folder/'policy.json').read_text())
    entries = {int(k):v for k, v in table.items()}
    _document('0'*64, entries)  # validate fields before embedding a literal
    frozen = {k:(v['chunks'], v['reuse']) for k, v in entries.items()}
    payload['e11_pipeline.py'] = (HERE/'e11_pipeline.py').read_bytes() + RECEIPT.encode()
    payload['e11_dispatch.py'] = ((HERE/'e11_dispatch.py').read_bytes()
                                 + f'\nTABLE = {frozen!r}\n'.encode() + RECEIPT.encode())
    substitutions = [
        ('from e9_pipeline import pipeline as _e9_pipeline', 'from e11_dispatch import dispatch as _e9_pipeline'),
        ('residual, h = _e9_forward(self, h, residual, combined_indices, gate_msa, shift_mlp, scale_mlp)',
         'return _e9_forward(self, h, residual, combined_indices, gate_msa, shift_mlp, scale_mlp, gate_mlp)'),
        ('        return indexed_gate(residual, gate_mlp, h, combined_indices)', ''),
        ('def _e9_forward(block, a, residual, indices, gate, shift, scale):',
         'def _e9_forward(block, a, residual, indices, gate, shift, scale, gate_mlp):'),
        ('get_tp_group().device_group, mode)', 'get_tp_group().device_group, mode, _e9_calls, gate_mlp)'),
    ]
    for old, new in substitutions:
        if text.count(old) != 1:
            raise ValueError('unverified E11 block adapter')
        text = text.replace(old, new)
    return text
