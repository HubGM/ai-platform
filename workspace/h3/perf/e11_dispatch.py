"""Rank consensus and exact-length table lookup for the isolated replay."""
import os

from e11_pipeline import run

# A validated, per-process snapshot is appended to this module before import.
TABLE = {}
_current = None


def choice(table, tokens, mode):
    if mode not in ('tuned', 'toggle'):
        raise ValueError('unknown replay mode')
    chunks, reuse = table.get(tokens, (1, False))
    if mode == 'toggle' and chunks > 1:
        reuse = not reuse
    return chunks, int(reuse), int(tokens in table)


def agree(votes):
    if len(votes) != 4 or len({r[0] for r in votes}) != 1:
        raise ValueError('inconsistent SP shape')
    if not all(v == votes[0] for v in votes):
        return 1, 0, 0
    _, chunks, reuse, hit = votes[0]
    if (chunks not in (1, 2, 4, 8) or reuse not in (0, 1) or hit not in (0, 1)
            or (chunks == 1 and reuse) or (chunks > 1 and not hit)):
        raise ValueError('invalid schedule')
    return chunks, reuse, hit


def dispatch(a, residual, indices, compute, group, mode, call, gate):
    import torch
    import torch.distributed as dist
    global _current
    n = len(a)
    request = call // 200
    if call % 200 == 0:
        if dist.get_world_size() != 4 or group is None or dist.get_world_size(group) != 2:
            raise ValueError('requires TP2 x SP2')
        vote = torch.tensor([n, *choice(TABLE, n, mode)], dtype=torch.int64, device=a.device)
        gathered = torch.empty(16, dtype=vote.dtype, device=a.device)
        dist.all_gather_into_tensor(gathered, vote)
        chunks, reuse, hit = agree(gathered.view(4, 4).tolist())
        _current = (request, n, mode, chunks, bool(reuse))
        os.write(1, (f'E11_PICK pid={os.getpid()} tokens={n} chunks={chunks} '
                     f'reuse={reuse} hit={hit}\n').encode())
    if _current is None or _current[:3] != (request, n, mode):
        raise ValueError('request changed mid-flight')
    chunks, reuse = _current[3:]
    return run(a, residual, indices, compute, group, gate, chunks, reuse, framework=(chunks == 1))
