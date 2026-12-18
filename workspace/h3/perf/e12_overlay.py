"""Process-private E12.4 head scheduling for the fixed, four-step E11 replay."""
import hashlib
import json
from pathlib import Path
import re

from tp_overlay import LIB, RECEIPT

HERE = Path(__file__).resolve().parent
PINS = {
    'distributed/a2a_permute': '01781466846beee41764fa724244699f17019eb93dc248ec300a74ccf3134e19',
    'attention/parallel/ulysses': '247e6138968e0e2ebdd112a944cad90ee312fa896896bb2d43777379a61f7a26',
    'attention/layer': 'aa432e0d05c0e77d0532309a0c0456aa264dc826bc2f467e28bf2e243c0a41f4',
    'attention/backends/cudnn_attn': '8e26a1f974fb729ba614a5ae2e54dd56d5726666d763736bfae3a5ef66bfda04',
    'distributed/parallel_state': '1ac64fad015d04b4efdf262c900c9e8aa75cfa35d690f3b8d10b3ce4e2fa349e',
    'distributed/comm': '53afabcc07522efabb06d4174967c471f9fe956846ef65de0816f6868dbb1a9a',
    'forward_context': '2a357a72d1615a12c70170046afcedfe642c633534eb33a0ee03f63d1c2de494',
}
MODES = {'native': (14, False), **{f'{op}_{i}':(i, op == 'overlap')
         for i in range(1,14) for op in ('serial','overlap')}}
VALID = (39777, 39804)
MARKER = re.compile(r'E12_(PICK|DONE) pid=(\d+) seq=(\d+) calls=(\d+) valid=(\d+) mode=([a-z0-9_]+?)'
                    r'(?=E(?:9_TP|11_PICK|12_PICK|12_DONE) |\b)')


def receipts(block, pids, mode, seq):
    matches = [(event, int(pid), int(s), int(n), int(valid), m)
               for event, pid, s, n, valid, m in MARKER.findall(block)]
    if (len(pids) != 4 or len(set(pids)) != 4 or mode not in MODES or seq < 1
            or len(matches) != 8 or block.count('E12_PICK') != 4 or block.count('E12_DONE') != 4):
        raise ValueError('incomplete E12 receipts')
    valid = matches[0][4]
    expected = [(event, pid, seq, calls, valid, mode)
                for event, calls in (('PICK', (seq-1)*200), ('DONE', seq*200)) for pid in pids]
    if valid not in VALID or sorted(matches) != sorted(expected) or any(
            [e[0] for e in matches if e[1] == pid] != ['PICK', 'DONE'] for pid in pids):
        raise ValueError('E12 shape, schedule or call count mismatch')
    return valid


# The parent E11 adapter tags only MiniMaxH3DiTBlock. Other users of
# MiniMaxH3Attention, including the token refiner, keep their own forward.
ENTRY = '''
        if hasattr(self, "_e12_main"):
            if (num_requests != 1 or reference_kv_state is not None or reference_kv_compact
                    or reference_kv_layer_index != self._e12_main or use_ring or vdn_window is not None
                    or self.vdn is not None or gate_compress is not None or packed_total != 39808
                    or metadata.attn_mask is not None or metadata.packed_padding is not None
                    or metadata.full_attn_spans is not None or used_q != used_kv):
                raise RuntimeError("expected single dense H3 FL2VA attention")
            return _e12_forward(self, q, k, v, metadata, used_kv)
'''

HELPER = r'''
from e12_sp import attention as _e12_attention
_e12_calls = 0
_e12_vote = None


def _e12_forward(module, q, k, v, metadata, valid):
    import os
    import torch.distributed as dist
    from vllm_omni.diffusion.distributed.parallel_state import get_sp_group
    from vllm_omni.diffusion.forward_context import get_ulysses_mode

    global _e12_calls, _e12_vote
    req, index = divmod(_e9_calls, 200)
    if (_e12_calls != _e9_calls or req >= len(_e12_schedule) or module._e12_main != index % 50
            or module._prefix != f"blocks.{module._e12_main}.attn" or torch.is_grad_enabled()):
        raise RuntimeError("unexpected E12 layer or request order")
    mode, first, asynchronous = _e12_schedule[req]
    layer = module.attention
    strategy = layer._get_active_parallel_strategy()
    impl, backend, _ = layer.effective_attention()
    tensors = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
    if (backend is None or backend.get_name() != "CUDNN_ATTN" or layer._schedule_configured
            or impl is not layer.attention or impl.causal or impl.softmax_scale != 128**-0.5
            or layer.is_paged_kv_active() or layer._scheduler_paged_kv or layer._kv_cache_dtype
            or strategy.name != "ulysses" or strategy._ulysses_a2a_permute or strategy._use_sync
            or (strategy._scatter_idx, strategy._gather_idx) != (2, 1)
            or get_ulysses_mode(default="strict") != "strict"
            or strategy._ulysses_pg is not get_sp_group().ulysses_group
            or not q.is_cuda or any(x.dtype != torch.bfloat16 or x.device != q.device
                or x.shape != (1,19904,28,128) or x.stride(-1) != 1 for x in tensors)):
        raise RuntimeError("E12 requires the pinned, unquantized cuDNN Ulysses2 setup")
    group = strategy._ulysses_pg
    decision = req, valid, first, int(asynchronous)
    if index == 0:
        if (dist.get_world_size() != 4 or dist.get_process_group_ranks(group) !=
                ([0,2] if dist.get_rank() % 2 == 0 else [1,3])):
            raise RuntimeError("unexpected E12 process groups")
        ballot = torch.tensor(decision, device=q.device, dtype=torch.int64)
        gathered = torch.empty(16, device=q.device, dtype=ballot.dtype)
        dist.all_gather_into_tensor(gathered, ballot)
        if (gathered.view(4,4).tolist() != [list(decision)]*4
                or type(valid) is not int or valid not in _e12_valid):
            raise RuntimeError(f"invalid E12 split decision or unqualified K/V prefix {valid}")
        _e12_vote = decision
        os.write(1, f"E12_PICK pid={os.getpid()} seq={req+1} calls={_e12_calls} valid={valid} mode={mode}\n".encode())
    if _e12_vote != decision:
        raise RuntimeError("E12 request changed mid-flight")
    if mode == "native":
        out = layer(*tensors, metadata)
    else:
        out = _e12_attention(*tensors, group, valid, first, asynchronous, impl.softmax_scale)
    if out.shape != tensors[0].shape or out.dtype != q.dtype or out.device != q.device:
        raise RuntimeError("invalid E12 output")
    _e12_calls += 1
    if index == 199:
        os.write(1, f"E12_DONE pid={os.getpid()} seq={req+1} calls={_e12_calls} valid={valid} mode={mode}\n".encode())
        _e12_vote = None
    return out.squeeze(0)
'''


def enhance(text, folder, payload):
    modes = json.loads((folder/'heads.json').read_text())
    if (folder.name != 'A-heads' or not isinstance(modes, list) or not modes
            or any(not isinstance(m, str) or m not in MODES for m in modes)
            or json.loads((folder/'schedule.json').read_text()) != ['tuned']*len(modes)):
        raise ValueError('invalid E12 head or TP schedule')
    for module, digest in PINS.items():
        path = LIB/'vllm_omni/diffusion'/(module + '.py')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('unverified E12 dependency '+module)
    init = '        self.adaln_proj = MiniMaxH3AdalnProj('
    call = '        return self.attention(\n            q.unsqueeze(0),'
    if any(text.count(s) != 1 for s in (init, call, '_e9_schedule = '+repr(('tuned',)*len(modes))+'\n',
                                       'from e11_dispatch import dispatch as _e9_pipeline')):
        raise ValueError('unexpected E12 overlay base')
    path = folder/'transport.json'
    transport = json.loads(path.read_text()) if path.exists() else 'nccl'
    if transport not in ('ce','nccl'):
        raise ValueError('unknown SP transport')
    helper = HELPER
    if transport=='ce':
        payload['e12_ce.py'] = (HERE/'e12_ce.py').read_bytes() + RECEIPT.encode()
        helper = helper.replace('from e12_sp import attention', 'from e12_ce import attention')
    frozen = tuple((mode, *MODES[mode]) for mode in modes)
    payload['e12_sp.py'] = (HERE/'e12_sp.py').read_bytes() + RECEIPT.encode()
    text = text.replace(init, '        self.attn._e12_main = self.layer_index\n'+init)
    return text.replace(call, ENTRY+call) + f'\n_e12_schedule = {frozen!r}\n_e12_valid = {VALID!r}\n' + helper
