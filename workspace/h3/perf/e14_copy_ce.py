"""E14 CE schedules, specialized once per process with E12's exact barriers.

Only the input submission block changes. All variants use E12's same CUDA
stream and symmetric buffers. Nothing is written back to the imported module.
"""
import hashlib
import inspect
from pathlib import Path

import e12_ce


BASE_SHA = 'd4ec5ed2e02c9db0d3cdfb8fd0254468f26b728526227c694c79c8a314e96d35'
INPUTS = '''        for i, group_inputs in enumerate(sends):
            for j,x in enumerate(group_inputs):
                push(i,j,x)
            handle.barrier()
            if not i and overlap:
                compute.wait_stream(transfer)
'''
FIRST = '''        for j,x in enumerate(sends[0]):
            push(0,j,x)
'''
READY = '''        handle.barrier()
        compute.wait_stream(transfer)
'''
REMOTE = '''        for j,x in enumerate(sends[1]):
            remote[1][j,rank].copy_(x[1-rank],non_blocking=True)
'''
LOCAL = '''        for j,x in enumerate(sends[1]):
            local[1][j,rank].copy_(x[rank],non_blocking=True)
'''


def specialize(policy):
    if policy == 'A':
        return e12_ce.attention
    if policy not in ('B', 'C'):
        raise ValueError('unexpected copy order')
    # C writes the second local slice only after the workspace entry
    # barrier, before publishing readiness of the first group to SDPA.
    inputs = FIRST + (READY + REMOTE + LOCAL if policy == 'B' else LOCAL + READY + REMOTE)
    inputs += '        handle.barrier()\n'
    src = inspect.getsource(e12_ce.attention)
    if (hashlib.sha256(Path(e12_ce.__file__).read_bytes()).hexdigest() != BASE_SHA
            or src.count(INPUTS) != 1):
        raise ValueError('unverified E12 code')
    namespace = vars(e12_ce).copy()
    exec(compile(src.replace(INPUTS, inputs), '<e14 copy '+policy+'>', 'exec'), namespace)
    return namespace['attention']


OPERATORS = {p: specialize(p) for p in 'ABC'}


def attention(q, k, v, group, valid, tag, first):
    if tag == 14 and first == 14:
        return e12_ce.attention(q, k, v, group, valid, first, False)
    if (not isinstance(tag, str) or not tag or tag != tag[0] + str(first)
            or tag[0] not in OPERATORS or not 0 < first < 14):
        raise ValueError('invalid CE variant')
    return OPERATORS[tag[0]](q, k, v, group, valid, first, True)
