"""E7/E8 inference-only TP2 schedule. A and each local FC2 output are consumed in place."""

MODES = ('serial_b', 'single', 'serial', 'dual')
SIZES = (2, 4, 8)


def pipeline(a, residual, indices, compute, group, mode, chunks):
    """A is local attention output including LoRA. compute returns residual and local B.

    NCCL work is enqueued on ProcessGroupNCCL's communication stream. wait()
    introduces the dependency on the current CUDA stream at the consumer, so
    unrelated chunks can still compute. All TP ranks submit A slices then B slices.
    """
    import torch
    import torch.distributed as dist

    if (mode not in MODES or chunks not in SIZES) and (mode, chunks) != ('native', 1):
        raise ValueError('invalid TP schedule')
    if (a.shape != (19904, 5376) or residual.shape != a.shape or indices.shape[0] != len(a)
            or not a.is_contiguous() or not a.is_cuda or a.dtype != torch.bfloat16
            or a.device != residual.device or a.device != indices.device or residual.dtype != a.dtype
            or group is None or dist.get_world_size(group) != 2):
        raise ValueError('expected a BF16 TP2 FL2VA block')
    if mode == 'native':
        dist.all_reduce(a, group=group)
        skip, b = compute(a, residual, indices)
        dist.all_reduce(b, group=group)
        return skip, b

    # Keep references alive through the final waits. Slice on rows only.
    aa = a.chunk(chunks)
    a_work, b_work = [], []
    skips, outputs = [], []
    if mode in ('single', 'serial_b'):
        dist.all_reduce(a, group=group)
    elif mode == 'dual':
        a_work = [dist.all_reduce(x, group=group, async_op=True) for x in aa]
    else:
        for x in aa:
            dist.all_reduce(x, group=group)
    for i, (x, r, ids) in enumerate(zip(aa, residual.chunk(chunks), indices.chunk(chunks), strict=True)):
        if a_work:
            a_work[i].wait()
        skip, b = compute(x, r, ids)
        skips.append(skip)
        outputs.append(b)
        if mode in ('single', 'dual'):
            b_work.append(dist.all_reduce(b, group=group, async_op=True))
        else:
            dist.all_reduce(b, group=group)
    # The residual is independent of the last B, so it may be joined first.
    skip = torch.cat(skips)
    for work in b_work:
        work.wait()
    return skip, torch.cat(outputs)
