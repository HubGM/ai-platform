"""E10 isolated pilot. All ranks agree before issuing the first adaptive TP collective.

The caller has turned off BOTH internal row reductions, so even the fallback
must invoke the framework reduction exactly once per projection. Never retry
after submitting a collective. The fixed experimental topology is TP2 x SP2.
"""
import os


def candidates(rows, lengths):
    """Screen observed GEMM row counts. Two chunks are a new trial, not a certified speedup."""
    from e9_precision import checked_table
    result = {}
    evidence = checked_table(rows, lengths)
    for n in sorted(lengths):
        checks = [r for r in evidence if r['tokens'] == n]
        if all(r['first_4'] == 'none' and r['different_4'] == 0
               and not any(r[k] for k in ('split_a', 'split_skip', 'split_b', 'split_final')) for r in checks):
            result[n] = 4
        elif all(r['first_2'] == 'none' and r['different_2'] == 0 for r in checks):
            result[n] = 2
    return result


def consensus(votes):
    if len(votes) != 4 or len({row[0] for row in votes}) != 1:
        raise ValueError('inconsistent H3 rank shapes')
    requested = votes[0][1]
    if requested in (2, 4) and all(row[1] == requested for row in votes):
        return requested
    return 1


def dual2(a, residual, indices, compute, group):
    import torch
    import torch.distributed as dist
    parts = list(zip(a.tensor_split(2), residual.tensor_split(2), indices.tensor_split(2), strict=True))
    work_a = [dist.all_reduce(x, group=group, async_op=True) for x, _, _ in parts]
    skips, outputs, work_b = [], [], []
    for event, (x, r, ids) in zip(work_a, parts, strict=True):
        event.wait()
        skip, b = compute(x, r, ids)
        skips.append(skip)
        outputs.append(b)
        work_b.append(dist.all_reduce(b, group=group, async_op=True))
    skip = torch.cat(skips)
    for event in work_b:
        event.wait()
    return skip, torch.cat(outputs)


# The loader embeds one immutable table in the private module for this replay.
TABLE = {}
_choice = None


def adaptive(a, residual, indices, compute, group, mode, call):
    import torch
    import torch.distributed as dist
    from e9_pipeline import pipeline
    global _choice
    if mode != 'auto' or group is None or dist.get_world_size(group) != 2 or dist.get_world_size() != 4:
        raise RuntimeError('E10 requires four workers and TP2')
    n = len(a)
    if (a.shape != (n, 5376) or not a.is_cuda or not a.is_contiguous() or a.dtype != torch.bfloat16
            or residual.shape != a.shape or residual.dtype != a.dtype or len(indices) != n
            or a.device != residual.device or a.device != indices.device or n < 4):
        raise RuntimeError('unexpected BF16 FL2VA input')
    if call % 200 == 0:
        proposed = TABLE.get(n, 1)
        vote = torch.tensor([n, proposed], dtype=torch.int64, device=a.device)
        gathered = torch.empty(8, dtype=vote.dtype, device=a.device)
        dist.all_gather_into_tensor(gathered, vote)
        chunks = consensus(gathered.view(4, 2).tolist())
        _choice = (n, chunks)
        os.write(1, f'E10_PICK pid={os.getpid()} tokens={n} chunks={chunks}\n'.encode())
    if _choice is None or _choice[0] != n:
        raise RuntimeError('row count changed within one denoising request')
    if _choice[1] == 2:
        return dual2(a, residual, indices, compute, group)
    return pipeline(a, residual, indices, compute, group, 'dual4' if _choice[1] == 4 else 'moved')
