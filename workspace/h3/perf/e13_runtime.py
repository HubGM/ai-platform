"""Request-scoped TP2 x Ulysses2 dispatch for the private FL2VA service.

The pipeline owns the scope, including cooperative cancellation. No tensors or
collective handles are retained beyond the block that consumes them.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import os
from threading import Lock
from types import MappingProxyType

from e11_pipeline import run


# The process-private loader appends a validated snapshot before import finishes.
TABLE = MappingProxyType({})
_active = ContextVar('h3_request', default=None)
_exclusive = Lock()


@dataclass
class State:
    rid: str
    layers: int = 0
    steps: int = 0
    calls: int = 0
    tokens: int = 0
    chunks: int = 1
    reuse: bool = False


def current():
    state = _active.get()
    if state is None:
        raise RuntimeError('no active FL2VA request')
    return state


def _record(event, state, fields):
    os.write(1, f'E13_{event} pid={os.getpid()} rid={state.rid} {fields}\n'.encode())


@contextmanager
def request_scope(request):
    if request.num_reqs != 1 or not isinstance(request.request_id, str) or not request.request_id:
        raise ValueError('expected one identified FL2VA request')
    state = State(hashlib.sha256(request.request_id.encode()).hexdigest()[:16])
    if not _exclusive.acquire(blocking=False):
        raise RuntimeError('concurrent diffusion forwards are unsupported')
    try:
        token = _active.set(state)
        status = 'error'
        try:
            yield
            if not state.calls or state.calls != state.steps * state.layers:
                raise RuntimeError('incomplete FL2VA forward')
            status = 'ok'
        except BaseException as error:
            if type(error).__name__ in ('DiffusionRequestAbortedError', 'CancelledError'):
                status = 'cancel'
            raise
        finally:
            _active.reset(token)
            _record('END', state, f'calls={state.calls} status={status}')
    finally:
        _exclusive.release()


def bind(context, layers):
    """Use the prepared H3 context only to validate this forward's contract."""
    state = current()
    if (state.layers or context['task'] != 'fl2va' or context['num_outputs'] != 1
            or context['num_steps'] != 4 or layers != 50
            or any(context.get(k) is not None for k in (
                'latent_refine', 'latent_upscale', 'continuation', 'latent_continuation', 'regenerate_source'))):
        raise ValueError('expected a single four-step FrameTurbo4 FL2VA clip')
    state.steps, state.layers = context['num_steps'], layers


def agree(votes):
    """Abort on request/shape mismatch. Fall back together on a policy disagreement."""
    if len(votes) != 4 or any(len(v) != 6 for v in votes) or len({tuple(v[:3]) for v in votes}) != 1:
        raise ValueError('inconsistent request or sequence across ranks')
    n = votes[0][2]
    if not 32 <= n <= 65536 or n % 32:
        raise ValueError('unsupported packed sequence')
    options = {tuple(v[3:]) for v in votes}
    if len(options) != 1:
        return 1, False, False
    chunks, reuse, hit = options.pop()
    if (chunks not in (1, 2, 4, 8) or reuse not in (0, 1) or hit not in (0, 1)
            or (chunks == 1 and reuse) or (chunks > 1 and not hit)):
        raise ValueError('invalid E13 policy')
    return chunks, bool(reuse), bool(hit)


def _decide(rid, n, device, group):
    import torch
    import torch.distributed as dist
    if dist.get_world_size() != 4 or group is None or dist.get_world_size(group) != 2:
        raise ValueError('requires TP2 x SP2')
    chunks, reuse = TABLE.get(n, (1, False))
    # Split the digest in half so every field fits in a signed int64.
    vote = torch.tensor([int(rid[:8], 16), int(rid[8:], 16), n, chunks, int(reuse), int(n in TABLE)],
                        dtype=torch.int64, device=device)
    gathered = torch.empty(vote.numel() * 4, dtype=vote.dtype, device=device)
    dist.all_gather_into_tensor(gathered, vote)
    return agree(gathered.view(4, -1).tolist())


def dispatch(layer, a, residual, indices, compute, group, gate):
    state = current()
    if (not state.layers or state.calls >= state.steps * state.layers
            or layer != state.calls % state.layers):
        raise RuntimeError('unexpected layer within FL2VA request')
    n = len(a)
    if not state.calls:
        state.chunks, state.reuse, hit = _decide(state.rid, n, a.device, group)
        state.tokens = n
        _record('PICK', state, f'tokens={n} chunks={state.chunks} reuse={int(state.reuse)} hit={int(hit)}')
    elif n != state.tokens:
        raise RuntimeError('sequence length changed during FL2VA request')
    result = run(a, residual, indices, compute, group, gate, state.chunks, state.reuse,
                 framework=(state.chunks == 1))
    state.calls += 1
    return result
