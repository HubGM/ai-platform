"""Inference-only TP2 H3 block tail. A is scratch, residual stays read-only."""


def run(a, residual, indices, compute, group, gate, chunks, reuse, *, framework=False):
    """Reduce local attention A and local FFN B, returning the final gated block.

    compute must return a fresh skip and local B as in the pinned H3 block.
    The caller gives up A on entry. With reuse, the result aliases its storage.
    The group, chunk count and schedule must match on both TP ranks.
    """
    import torch
    import torch.distributed as dist

    if (type(chunks) is not int or chunks not in (1, 2, 4, 8)
            or type(reuse) is not bool or type(framework) is not bool
            or (framework and chunks != 1) or (reuse and chunks == 1)):
        raise ValueError('unexpected E11 schedule')
    if (torch.is_grad_enabled() or a.ndim != 2 or a.shape[1] != 5376 or not 32 <= len(a) <= 65536
            or len(a) % 32 or not a.is_cuda or a.dtype != torch.bfloat16 or not a.is_contiguous()
            or residual.shape != a.shape or residual.dtype != a.dtype or not residual.is_contiguous()
            or indices.shape != (len(a),) or indices.dtype not in (torch.long, torch.int32)
            or gate.ndim != 2 or not len(gate) or gate.shape[1] != 5376 or gate.stride(1) != 1
            or gate.dtype != a.dtype or group is None or dist.get_world_size(group) != 2):
        raise ValueError('expected a BF16 TP2 FL2VA inference block')
    storage = a.untyped_storage().data_ptr()
    for t in (residual, indices, gate):
        if t.device != a.device or t.untyped_storage().data_ptr() == storage:
            raise ValueError('A must have independent storage on the same device')

    from vllm_omni.diffusion.layers.indexed_modulation import _indexed_gate_kernel, indexed_gate

    if chunks == 1:
        if framework:
            from vllm.distributed import tensor_model_parallel_all_reduce as reduce
            skip, b = compute(reduce(a), residual, indices)
            return indexed_gate(skip, gate, reduce(b), indices)
        dist.all_reduce(a, group=group)
        skip, b = compute(a, residual, indices)
        dist.all_reduce(b, group=group)
        return indexed_gate(skip, gate, b, indices)

    parts = tuple(zip(a.tensor_split(chunks), residual.tensor_split(chunks),
                      indices.tensor_split(chunks), strict=True))
    work_a = [dist.all_reduce(x, group=group, async_op=True) for x, _, _ in parts]
    skips, outputs, work_b = [], [], []
    for work, (x, r, ids) in zip(work_a, parts, strict=True):
        work.wait()
        skip, b = compute(x, r, ids)
        skips.append(skip)
        outputs.append(b)
        work_b.append(dist.all_reduce(b, group=group, async_op=True))
    if not reuse:
        skip = torch.cat(skips)
        for work in work_b:
            work.wait()
        b = torch.cat(outputs)
        del skips, outputs, work_a, work_b
        return indexed_gate(skip, gate, b, indices)

    # All reads of A are queued on this stream. Keep each B alive through
    # its wait and feed it directly to the same FP32 gate as indexed_gate.
    for (dst, _, ids), skip, b, work in zip(parts, skips, outputs, work_b, strict=True):
        work.wait()
        _indexed_gate_kernel[(len(dst),)](
            dst, skip, gate, b, ids, 5376, dst.stride(0), skip.stride(0),
            gate.stride(0), b.stride(0), ids.stride(0), 0, block_n=8192, num_warps=8)
    return a
