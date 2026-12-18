"""E9 TP2 ablation. Only the positions of the Work waits differ across split modes."""


def pipeline(a, residual, indices, compute, group, mode):
    """Consume local attention output A and local FFN output B, including LoRA."""
    import torch
    import torch.distributed as dist

    if mode not in ('moved', 'torch', 'serial4', 'single4', 'dual4'):
        raise ValueError('unknown E9 mode')
    if (a.ndim != 2 or a.shape[1] != 5376 or len(a) < 4 or not a.is_cuda or not a.is_contiguous()
            or residual.shape != a.shape or indices.shape[0] != len(a) or a.dtype != torch.bfloat16
            or residual.dtype != a.dtype or residual.device != a.device or indices.device != a.device
            or group is None or dist.get_world_size(group) != 2):
        raise ValueError('expected a BF16 TP2 FL2VA block')
    if mode == 'moved':
        from vllm.distributed import tensor_model_parallel_all_reduce as reduce
        skip, b = compute(reduce(a), residual, indices)
        return skip, reduce(b)
    if mode == 'torch':
        dist.all_reduce(a, group=group)
        skip, b = compute(a, residual, indices)
        dist.all_reduce(b, group=group)
        return skip, b

    def submit(tensor):
        return dist.all_reduce(tensor, group=group, async_op=True)

    return split(a, residual, indices, compute, submit, torch.cat, mode)


def split(a, residual, indices, compute, submit, cat, mode):
    """Submit A0..3 then B0..3 on both ranks. Keep buffers alive through all waits."""
    rows = a.tensor_split(4)
    a_work, b_work, skips, outputs = [], [], [], []
    for x in rows:
        a_work.append(submit(x))
        if mode != 'dual4':
            a_work[-1].wait()
    chunks = zip(rows, residual.tensor_split(4), indices.tensor_split(4), strict=True)
    for i, (x, r, ids) in enumerate(chunks):
        if mode == 'dual4':
            a_work[i].wait()
        skip, b = compute(x, r, ids)
        skips.append(skip)
        outputs.append(b)
        b_work.append(submit(b))
        if mode == 'serial4':
            b_work[-1].wait()
    skip = cat(skips)
    if mode != 'serial4':
        for work in b_work:
            work.wait()
    return skip, cat(outputs)
