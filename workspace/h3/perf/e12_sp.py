"""Two-stage Ulysses exchange for one H3 FL2VA request with a valid K/V prefix.

All peers in the SP group must agree on the schedule before entering this code.
Caller handles layout/metadata eligibility and model-level fallback.
"""
import math

SHAPE = (1, 19904, 28, 128)
HEADS = SHAPE[2] // 2


def pack(x, offset, heads):
    # Preserve the destination axis. For h=3 send [0,1,2] and [14,15,16].
    return x[0].unflatten(1, (2, HEADS))[:, :, offset:offset+heads].transpose(0, 1).contiguous()


def restore(parts):
    import torch
    # Reverse exchange receives [source SP, local rows, group heads, width].
    # Concatenating flattened groups would interleave heads from the two peers.
    return torch.cat([x.transpose(0, 1) for x in parts], dim=2).flatten(1, 2).unsqueeze(0)


def sdpa(q, k, v, valid, scale):
    # Match CuDNNAttentionImpl's mask-free path for a single packed document.
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        y = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k[:, :valid].transpose(1, 2), v[:, :valid].transpose(1, 2),
            attn_mask=None, dropout_p=0.0, is_causal=False, scale=scale, enable_gqa=False)
    return y.transpose(1, 2)


def attention(q, k, v, group, valid, first, overlap, scale=None):
    """Return local BF16 [1,19904,28,128]. first=14 selects vLLM-Omni exchange."""
    import torch
    import torch.distributed as dist
    if (type(first) is not int or not 0 < first <= HEADS or type(overlap) is not bool
            or (first == HEADS and overlap) or type(valid) is not int or not 1 < valid <= 2*SHAPE[1]
            or torch.is_grad_enabled() or group is None or dist.get_world_size(group) != 2
            or not q.is_cuda or any(x.device != q.device or x.dtype != torch.bfloat16
                                   or x.shape != SHAPE or x.stride(-1) != 1 for x in (q, k, v))):
        raise ValueError('requires H3 BF16 SP2 inference with one full-length Q shard')
    scale = SHAPE[-1]**-0.5 if scale is None else scale
    if not isinstance(scale, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError('invalid attention scale')
    if first == HEADS:
        from vllm_omni.diffusion.distributed.comm import all_to_all_4D
        full = tuple(all_to_all_4D(x, 2, 1, group=group) for x in (q, k, v))
        return all_to_all_4D(sdpa(*full, valid, scale), 1, 2, group=group)

    # PyTorch NCCL enqueues its own stream behind the producer on the current
    # stream. Work.wait() here places the reverse dependency on that stream.
    # Both schedules submit Q0 K0 V0 Q1 K1 V1 O0 O1, using the same buffers.
    sent, recv, work = [], [], []

    def exchange(src):
        dst = torch.empty_like(src)
        sent.append(src)
        recv.append(dst)
        work.append(dist.all_to_all_single(dst, src, group=group, async_op=True))
        if not overlap:
            work[-1].wait()
        return dst

    lengths = (first, HEADS-first)
    for offset, n in zip((0, first), lengths, strict=True):
        for x in (q, k, v):
            exchange(pack(x, offset, n))
    outputs = []
    for i, n in enumerate(lengths):
        base = i*3
        if overlap:
            for op in work[base:base+3]:
                op.wait()
        full = tuple(x.view(1, -1, n, SHAPE[-1]) for x in recv[base:base+3])
        y = sdpa(*full, valid, scale)
        outputs.append(exchange(y.contiguous().view(2, SHAPE[1], n, SHAPE[-1])))
    if overlap:
        for op in work[-2:]:
            op.wait()
    return restore(outputs)
