"""Inference only. Fuse H3 Q/K normalization, half-split RoPE and SP2 send packing."""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _qk_rope_pack(Q, K, WQ, WK, Table, Send, T, SQ, SK, ST,
                  EPS: tl.constexpr, HALF: tl.constexpr, HEADS: tl.constexpr):
    # Each program owns one token and a group of heads from either Q or K.
    token = tl.program_id(0).to(tl.int64)
    which = tl.program_id(2)
    h = tl.program_id(1) * HEADS + tl.arange(0, HEADS)
    d = tl.arange(0, 128)
    if which == 0:
        row = Q + token * SQ
        weight = WQ
    else:
        row = K + token * SK
        weight = WK
    valid = h[:, None] < 2 * HALF
    x = tl.load(row + h[:, None] * 128 + d[None, :], valid, 0).to(tl.float32)
    w = tl.load(weight + d).to(tl.float32)
    gain = tl.rsqrt(tl.sum(x * x, axis=1) * (1. / 128.) + EPS)
    # Keep the model's BF16 rounding boundary *before* applying RoPE.
    z = (x * gain[:, None] * w[None, :]).to(tl.bfloat16).to(tl.float32)
    # Pair (i, i+48) in the first 96 dimensions. Keep the last 32 untouched.
    mate = tl.where(d < 48, d + 48, d - 48)
    partner = tl.gather(z, tl.broadcast_to(mate[None, :], (HEADS, 128)), axis=1)
    freq = tl.where(d < 48, d, tl.where(d < 96, d - 48, 0))
    coeff = Table + token * ST + freq
    c = tl.load(coeff).to(tl.float32)
    s = tl.load(coeff + 48).to(tl.float32)
    lo = z * c[None, :] - partner * s[None, :]
    hi = z * c[None, :] + partner * s[None, :]
    rot = tl.where(d[None, :] < 48, lo, tl.where(d[None, :] < 96, hi, z))
    # [Q/K, destination SP rank, token, local head, D], already contiguous for NCCL.
    dest = (which * 2 + (h >= HALF).to(tl.int32)).to(tl.int64)
    off = ((dest * T + token) * HALF + h % HALF) * 128
    tl.store(Send + off[:, None] + d[None, :], rot, valid)


def pack(q, k, q_weight, k_weight, rope_table, eps):
    """Return contiguous [2,T,H/2,128] send buffers. Never reinterpret as [T,H,128]."""
    inputs = (q,k,q_weight,k_weight,rope_table)
    if (not q.is_cuda or any(x.device != q.device or x.dtype != torch.bfloat16 for x in inputs)
            or q.ndim != 3 or q.shape[1:] not in ((28,128),(56,128)) or k.shape != q.shape
            or any(x.stride()[1:] != (128,1) for x in (q,k))
            or any(x.shape != (128,) or not x.is_contiguous() for x in (q_weight,k_weight))
            or rope_table.shape != (q.shape[0],96) or rope_table.stride(1) != 1
            or not math.isfinite(eps) or eps <= 0):
        raise ValueError('expected H3 BF16 CUDA Q/K, 28 or 56 heads, D=128, half-split rotary D=96')
    if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
        raise ValueError('H3 Q/K pack is inference only')
    t, heads, _ = q.shape
    send = q.new_empty((2,2,t,heads//2,128))
    if t:
        with torch.cuda.device(q.device):
            _qk_rope_pack[(t,triton.cdiv(heads,8),2)](
                q,k,q_weight,k_weight,rope_table,send,t,
                q.stride(0),k.stride(0),rope_table.stride(0),
                EPS=eps,HALF=heads//2,HEADS=8,num_warps=8)
    return send.unbind(0)
