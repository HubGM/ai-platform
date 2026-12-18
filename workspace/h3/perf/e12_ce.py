"""SP2 overlap using contiguous peer copies into two disjoint symmetric-memory slots.

Only for the fixed, single-flight H3 benchmark. The caller stream owns the
workspace until it has consumed the returned output. The next forward starts
with a peer barrier so no peer can overwrite a still-live slot.
"""
import math
from e12_sp import SHAPE, HEADS, attention as native, pack, restore, sdpa

STREAMS = {}
ELEMENTS = math.prod(SHAPE)
WORKSPACE_MIB = 4*ELEMENTS*2/2**20


def views(flat, first):
    if flat.numel()!=4*ELEMENTS or not 0 < first < HEADS:
        raise ValueError('unexpected symmetric workspace')
    return tuple(x.view(4,2,SHAPE[1],n,SHAPE[-1]) for n,x in zip((first,HEADS-first),
                 flat.split([4*ELEMENTS*h//HEADS for h in (first,HEADS-first)]),strict=True))


def attention(q,k,v,group,valid,first,overlap,scale=None):
    import torch
    import torch.distributed as dist
    from vllm_omni.diffusion.distributed import a2a_permute as ce
    if first==HEADS:
        return native(q,k,v,group,valid,first,overlap,scale)
    if (type(first) is not int or first not in range(1,HEADS) or type(overlap) is not bool
            or type(valid) is not int or not 1 < valid <= SHAPE[1]*2 or group is None
            or not q.is_cuda or torch.is_grad_enabled() or dist.get_world_size(group)!=2
            or any(x.shape!=SHAPE or x.device!=q.device or x.dtype!=torch.bfloat16 or x.stride(-1)!=1
                   for x in (q,k,v))):
        raise ValueError('expected one BF16 SP2 request')
    scale = SHAPE[-1]**-0.5 if scale is None else scale
    if not isinstance(scale,float) or not math.isfinite(scale) or scale<=0:
        raise ValueError('invalid attention scale')
    key = q.device, group.group_name
    compute = torch.cuda.current_stream(q.device)
    if key not in STREAMS:
        STREAMS[key] = torch.cuda.Stream(device=q.device)
    transfer = STREAMS[key]
    shape = (4*ELEMENTS,)
    buf = ce._get_symm_buffer(shape,q.dtype,*key)
    handle = ce._SYMM_WORKSPACES[key].handle
    rank = handle.rank
    if rank!=dist.get_rank(group) or rank not in (0,1):
        raise ValueError('unexpected symmetric-memory rank')
    peer = handle.get_buffer(1-rank,shape,q.dtype)
    if (peer.device!=q.device or buf.data_ptr()!=handle.buffer_ptrs[rank]
            or peer.data_ptr()!=handle.buffer_ptrs[1-rank]):
        raise ValueError('unverified peer workspace')
    local, remote = views(buf,first),views(peer,first)
    lengths = (first,HEADS-first)
    sends = [[pack(x,offset,n) for x in (q,k,v)]
             for offset,n in zip((0,first),lengths,strict=True)]

    def push(i,j,x):
        # Disjoint source-rank slices, ordinary device copies with peer mappings.
        remote[i][j,rank].copy_(x[1-rank],non_blocking=True)
        local[i][j,rank].copy_(x[rank],non_blocking=True)

    transfer.wait_stream(compute)
    with torch.cuda.stream(transfer):
        handle.barrier()
        for i, group_inputs in enumerate(sends):
            for j,x in enumerate(group_inputs):
                push(i,j,x)
            handle.barrier()
            if not i and overlap:
                compute.wait_stream(transfer)
        both_inputs = transfer.record_event()
    answers = []
    for i,n in enumerate(lengths):
        if not overlap:
            compute.wait_stream(transfer)
        elif i:
            compute.wait_event(both_inputs)
        full = tuple(x.view(1,-1,n,SHAPE[-1]) for x in local[i][:3].unbind(0))
        out = sdpa(*full,valid,scale).contiguous().view(2,SHAPE[1],n,SHAPE[-1])
        answers.append(out)
        transfer.wait_stream(compute)
        with torch.cuda.stream(transfer):
            push(i,3,out)
            handle.barrier()
    compute.wait_stream(transfer)
    return restore([x[3] for x in local])
