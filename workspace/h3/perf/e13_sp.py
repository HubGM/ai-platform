"""Optional, request-scoped SP2 copy stream in the isolated E13 worker.

A service without sp.json uses the unmodified E13 overlay. The launcher admits
policies only after the E12 tests. Workers use a frozen snapshot, not live JSON.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re


VALID = (39777, 39804)
SPLITS = (3, 11, 4, 10, 7)
NATIVE = 14
FIRST = None  # frozen in the private worker copy


def policy_first(policy):
    if (not isinstance(policy, dict) or set(policy) != {'first', 'transport', 'valid'}
            or policy['transport'] != 'ce' or type(policy['first']) is not int or policy['first'] not in SPLITS
            or policy['valid'] != list(VALID) or any(type(v) is not int for v in policy['valid'])):
        raise ValueError('unexpected E13 SP policy')
    return policy['first']


def agree(votes):
    """All ranks must see the same request and layout. Conflicting plans revert to native."""
    if (len(votes) != 4 or any(len(row) != 5 or any(type(v) is not int for v in row) for row in votes)
            or len({tuple(row[:4]) for row in votes}) != 1):
        raise ValueError('inconsistent SP request, row count or K/V prefix')
    high, low, n, valid, first = votes[0]
    if (not 0 <= high < 2**32 or not 0 <= low < 2**32 or not 32 <= n <= 65536 or n % 32
            or not 0 < valid <= n*2 or any(row[4] not in (*SPLITS, NATIVE) for row in votes)):
        raise ValueError('invalid SP decision')
    if n != 19904 or valid not in VALID or any(row[4] != first for row in votes):
        return NATIVE
    return first


def _vote(rid, rows, valid, first, device):
    import torch
    import torch.distributed as dist
    if dist.get_world_size() != 4:
        raise ValueError('expected four SP2 x TP2 processes')
    vote = torch.tensor([int(rid[:8],16), int(rid[8:],16), rows, valid, first],
                        dtype=torch.int64, device=device)
    gathered = torch.empty(vote.numel()*4, dtype=vote.dtype, device=device)
    dist.all_gather_into_tensor(gathered, vote)
    return agree(gathered.view(4,-1).tolist())


def _eligible_group(layer, tensors, metadata, valid, dense):
    """Only admit the exact E12 cuDNN layout and the original Ulysses group."""
    if not dense or valid not in VALID or tensors[0].shape[1] != 19904:
        return None
    import torch
    import torch.distributed as dist
    from vllm_omni.diffusion.distributed import a2a_permute as ce
    from vllm_omni.diffusion.distributed.parallel_state import get_sp_group
    from vllm_omni.diffusion.forward_context import get_ulysses_mode

    impl, backend, _ = layer.effective_attention()
    strategy = layer._get_active_parallel_strategy()
    q = tensors[0]
    if (metadata.attn_mask is not None or metadata.packed_padding is not None
            or metadata.full_attn_spans is not None or backend is None or backend.get_name() != 'CUDNN_ATTN'
            or layer._schedule_configured or impl is not layer.attention or impl.causal
            or impl.softmax_scale != 128**-0.5 or layer.is_paged_kv_active()
            or layer._scheduler_paged_kv or layer._kv_cache_dtype
            or strategy.name != 'ulysses' or strategy._ulysses_a2a_permute or strategy._use_sync
            or (strategy._scatter_idx, strategy._gather_idx) != (2,1)
            or get_ulysses_mode(default='strict') != 'strict'
            or strategy._ulysses_pg is not get_sp_group().ulysses_group
            or not q.is_cuda or torch.is_grad_enabled()
            or any(x.dtype != torch.bfloat16 or x.device != q.device or x.shape != (1,19904,28,128)
                   or x.stride(-1) != 1 for x in tensors)):
        return None
    group = strategy._ulysses_pg
    if group is None or dist.get_process_group_ranks(group) != ([0,2] if dist.get_rank()%2 == 0 else [1,3]):
        raise RuntimeError('invalid Ulysses process group')
    # The transport owns one workspace per device/group on a single stream.
    workspace = ce._SYMM_WORKSPACES.get((q.device, group.group_name))
    if workspace is not None and workspace.stream_id != torch.cuda.current_stream(q.device).cuda_stream:
        return None
    return group


@dataclass
class Decision:
    rows: int
    valid: int
    first: int
    calls: int = 0


def forward(module, q, k, v, metadata, valid, dense):
    import e13_runtime as runtime
    import e12_ce

    state = runtime.current()
    if (not state.layers or state.calls >= state.layers*state.steps
            or module._e13_sp_layer != state.calls % state.layers
            or module._prefix != f'blocks.{module._e13_sp_layer}.attn'
            or type(valid) is not int or FIRST not in SPLITS):
        raise RuntimeError('unexpected SP request, layer or prefix')
    layer = module.attention
    inputs = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
    n = q.shape[0]
    # The request state is owned and released by e13_runtime.request_scope,
    # including the cancellation and error paths. Never retain tensor handles.
    decision = getattr(state, 'sp', None)
    if decision is None:
        if state.calls:
            raise RuntimeError('SP decision missing after first layer')
        group = _eligible_group(layer, inputs, metadata, valid, dense)
        first = _vote(state.rid, n, valid, FIRST if group is not None else NATIVE, q.device)
        decision = state.sp = Decision(n, valid, first)
        transport = 'native' if first == NATIVE else 'ce'
        runtime._record('SP', state, f'tokens={n} valid={valid} first={first} transport={transport}')
    elif (decision.calls != state.calls or decision.rows != n or decision.valid != valid
          or state.tokens != n):
        raise RuntimeError('SP order or shape changed within a request')
    elif decision.first != NATIVE:
        group = _eligible_group(layer, inputs, metadata, valid, dense)

    if decision.first == NATIVE:
        out = layer(*inputs, metadata)
    else:
        # Never change transport after starting a request's peer schedule.
        if group is None or decision.first != FIRST:
            raise RuntimeError('lost SP eligibility within a request')
        out = e12_ce.attention(*inputs, group, valid, decision.first, True, module.softmax_scale)
    if out.shape != inputs[0].shape or out.dtype != q.dtype or out.device != q.device:
        raise RuntimeError('invalid SP output')
    decision.calls += 1
    return out.squeeze(0)


ENTRY = '''
        if hasattr(self, "_e13_sp_layer"):
            dense = (num_requests == 1 and reference_kv_state is None and not reference_kv_compact
                     and reference_kv_layer_index == self._e13_sp_layer and not use_ring
                     and vdn_window is None and self.vdn is None and gate_compress is None
                     and packed_total == 39808 and used_q == used_kv)
            return _e13_sp.forward(self, q, k, v, metadata, used_kv, dense)
'''


def enhance(folder, payload):
    """Modify only the isolated E13 payload, before writing worker scripts."""
    import e12_overlay
    import e13_overlay
    from tp_overlay import LIB, RECEIPT
    if folder.name != 'A-service' or 'e13_sp.py' in payload:
        raise ValueError('unexpected SP adapter target')
    policy = json.loads((folder/'sp.json').read_text(), object_pairs_hook=e13_overlay._unique)
    first = policy_first(policy)
    pins = {**e12_overlay.PINS,
            'distributed/a2a_permute': '01781466846beee41764fa724244699f17019eb93dc248ec300a74ccf3134e19'}
    for module, digest in pins.items():
        path = LIB/'vllm_omni/diffusion'/(module+'.py')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('unverified E13 SP dependency '+module)
    blocks = payload['minimax_h3_blocks.py'].decode()
    runtime = payload['e13_runtime.py'].decode()
    init = '        self.adaln_proj = MiniMaxH3AdalnProj('
    call = '        return self.attention(\n            q.unsqueeze(0),'
    validate = '    n = len(a)\n'
    if (any(blocks.count(s) != 1 for s in (init, call, 'return _e13.dispatch('))
            or runtime.count(validate) != 1):
        raise ValueError('unexpected E13 SP adapter base')
    blocks = blocks.replace(init, '        self.attn._e13_sp_layer = self.layer_index\n'+init)
    blocks = blocks.replace(call, ENTRY+call) + '\nimport e13_sp as _e13_sp\n'
    # An E13_END receipt now proves each TP call followed one completed,
    # shape-matched SP call, including on a partially denoised request.
    coupling = '''    if not hasattr(state, 'sp') or state.sp.calls != state.calls+1 or state.sp.rows != n:
        raise RuntimeError('SP and TP did not advance together')
'''
    new = {'minimax_h3_blocks.py': blocks.encode(),
           'e13_runtime.py': runtime.replace(validate, validate+coupling).encode()}
    here = Path(__file__).resolve().parent
    for name in ('e12_sp.py','e12_ce.py','e13_sp.py'):
        data = (here/name).read_text()
        if name == 'e13_sp.py':
            data += f'\nFIRST = {first}\nimport e12_ce\n'
        new[name] = (data + RECEIPT).encode()
    for name, data in new.items():
        compile(data, name, 'exec')
    payload.update(new)


MARKER = re.compile(r'E13_SP pid=(\d+) rid=([0-9a-f]{16}) tokens=(\d+) valid=(\d+) first=(\d+) '
                    r'transport=(ce|native)(?=E13_|\b)')


def receipts(block, pids, decision, policy):
    """Cross-check a measured E13 SP request against verified TP/end receipts."""
    first = policy_first(policy)
    matches = MARKER.findall(block)
    if (len(pids) != 4 or len(set(pids)) != 4 or block.count('E13_SP') != 4 or len(matches) != 4
            or {int(row[0]) for row in matches} != set(pids) or len({row[1:] for row in matches}) != 1):
        raise ValueError('inconsistent SP worker receipts')
    _, rid, n, valid, h, transport = matches[0]
    n, valid, h = int(n), int(valid), int(h)
    if (rid != decision['rid'] or n != decision['tokens_per_rank'] or not 0 < valid <= 2*n
            or (h,transport) != ((first,'ce') if n == 19904 and valid in VALID else (NATIVE,'native'))):
        raise ValueError('SP receipt differs from request or measured policy')
    return dict(sp_valid=valid, sp_first=h, sp_transport=transport)
