"""E7/E8 private, version-pinned four-GPU FL2VA replay adapter."""
import hashlib
import json
from pathlib import Path
import re

import compile_patch
from qk_overlay import LIB, require_research

HERE = Path(__file__).resolve().parent
BLOCK = compile_patch.MODULE
PINS = {
    BLOCK: compile_patch.PIN,
    'vllm.lora.layers.row_parallel_linear': '9ede1b9493cc6e31236f9303859a2def894841a089125d07cdb389c4fae6608a',
    'vllm_omni.lora.layers.row_parallel_linear': '7862ee03a4244797bdd9f7643d1960eefa13d6cdc274a4d11e19ab810e4839db',
    'vllm_omni.lora.layers.base_linear': 'd60ecc9aea9227ffaf0f7dabe2280444fa104194d7ce96dd147be8d6736bb10e',
    'vllm_omni.diffusion.distributed.group_coordinator': '7a8391f3d3ef9b97a2badf1d854bedbeebd29c142fa727d987a25377591ea4c5',
    'vllm_omni.diffusion.layers.indexed_modulation': 'c4011f98fc12a0d7fe105a04cf185729020669d3479aa73a43c0d2ae9f9dc47b',
}
RECEIPT = """
def _e78_receipt():
    import hashlib, os
    from pathlib import Path
    p = Path(__file__)
    (p.parent / f"{p.stem}.{os.getpid()}.sha256").write_text(hashlib.sha256(p.read_bytes()).hexdigest())
_e78_receipt()
"""

# The Omni LoRA wrapper calls apply() to accumulate its local LoRA contribution
# before consulting base_layer.reduce_results. Only change the two base layers
# of the main DiT block, before LoRA is attached. The refiner shares the same
# attention and MLP classes, so changing those classes would corrupt its output.
INIT = """
        if prefix != f"blocks.{layer_index}" or quant_config is not None:
            raise RuntimeError("E7/E8 requires an unquantized FL2VA DiT")
        for row in (self.attn.out_proj, self.mlp.fc2):
            if not (row.tp_size == 2 and row.input_is_parallel and row.reduce_results and row.bias is None):
                raise RuntimeError("unexpected TP2 projection")
            row.reduce_results = False
"""
CALL = """
        if (num_requests != 1 or packed_total != 39808 or reference_kv_state is not None
                or reference_kv_compact or vdn_window is not None or self.attn.vdn is not None):
            raise RuntimeError("E7/E8 expects one fixed-size FL2VA request")
        residual, h = _e78_forward(self, h, residual, combined_indices, gate_msa, shift_mlp, scale_mlp)
"""
HELPER = r'''
from e78_pipeline import pipeline as _e78_pipeline
_e78_calls = 0

@torch.compiler.disable
def _e78_forward(block, a, residual, indices, gate, shift, scale):
    import os
    from vllm.distributed import get_tp_group
    from vllm_omni.lora.layers.row_parallel_linear import OmniRowParallelLinearWithLoRA
    global _e78_calls
    for row in (block.attn.out_proj, block.mlp.fc2):
        if (not isinstance(row, OmniRowParallelLinearWithLoRA) or row.base_layer.reduce_results
                or row._diffusion_lora_active_slices != (True,)):
            raise RuntimeError("expected local FrameTurbo4 row projection including LoRA")
    if getattr(block.mlp.fc1, "_diffusion_lora_active_slices", None) != (True, True):
        raise RuntimeError("expected both FrameTurbo4 FC1 slices")
    def compute(reduced, r, ids):
        x, h = indexed_gate_rms_norm_scale_shift(
            r, gate, reduced, block.norm2.weight, shift, scale, ids, block.norm2.variance_epsilon)
        return x, block.mlp(h)
    result = _e78_pipeline(a, residual, indices, compute, get_tp_group().device_group, %r, %d)
    _e78_calls += 1
    if _e78_calls %% 200 == 0:
        os.write(1, f"E78_TP pid={os.getpid()} calls={_e78_calls} tokens={a.shape[0]}\n".encode())
    return result
'''


def schedule(variant):
    match = re.fullmatch(r'A-(single|dual)([248])', variant)
    if not match:
        raise ValueError('unsupported E7/E8 variant')
    return match[1], int(match[2])


def blocks(src, variant):
    mode, chunks = schedule(variant)
    init = '        self.adaln_proj = MiniMaxH3AdalnProj('
    middle = '        x, h = indexed_gate_rms_norm_scale_shift('
    end = '        return indexed_gate(residual, gate_mlp, h, combined_indices)'
    if any(src.count(anchor) != 1 for anchor in (init, middle, end)):
        raise ValueError('unexpected E7/E8 block source')
    src = src.replace(init, INIT + init)
    return src[:src.index(middle)] + CALL + src[src.index(end):] + HELPER % (mode, chunks)


def files(variant):
    payload = {'sitecustomize.py': compile_patch.LOADER.encode()}
    for name, expected in PINS.items():
        raw = (LIB/(name.replace('.', '/')+'.py')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError('unverified E7/E8 source '+name)
        if name == BLOCK:
            text = raw.decode()
            if variant != 'A-default':
                text = blocks(text, variant)
                payload['e78_pipeline.py'] = (HERE/'tp_pipeline.py').read_bytes() + RECEIPT.encode()
            payload['minimax_h3_blocks.py'] = (text+RECEIPT).encode()
    for name, data in payload.items():
        compile(data, name, 'exec')
    return payload


def configure(folder, env):
    require_research()
    if (env.get('H3_PARTITION') != 'FrameTurbo4' or env.get('CUDA_VISIBLE_DEVICES') != '0,3,1,4'
            or env.get('H3_GPU_GROUP') != 'numa0' or env.get('H3_FRAME4_MODE') != 'default'):
        raise ValueError('E7/E8 requires the default four-card FrameTurbo4 replay')
    payload = files(folder.name)
    path = folder/'tp-overlay'
    path.mkdir(mode=0o700)
    for name, data in payload.items():
        (path/name).write_bytes(data)
    env.update(PYTHONPATH=str(path), PYTHONDONTWRITEBYTECODE='1')


def verify(folder):
    path = folder/'tp-overlay'
    workers = json.loads((folder/'rank.json').read_text())['workers']
    pids = {w['pid'] for w in workers}
    if len(pids) != 4 or len(workers) != 4:
        raise ValueError('expected four E7/E8 workers')
    digest = hashlib.sha256()
    for name, data in files(folder.name).items():
        if (path/name).read_bytes() != data:
            raise ValueError('unexpected E7/E8 overlay source')
        digest.update(data)
        if name != 'sitecustomize.py':
            for pid in pids:
                receipt = path/f'{Path(name).stem}.{pid}.sha256'
                if not receipt.is_file() or receipt.read_text() != hashlib.sha256(data).hexdigest():
                    raise ValueError(f'invalid E7/E8 import receipt {receipt}')
    return digest.hexdigest()
