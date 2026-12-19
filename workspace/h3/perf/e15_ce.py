"""Bounded, single-flight E15 SP2 workspace. Reuse the pinned E12 A schedule."""
from functools import cache
from math import prod
from types import FunctionType

import e12_ce
import e12_sp
from e15_shapes import NEW, SPLITS, rows_for, shape

# Both ranks ask for the same maximum buffer from the very first request.
# Active slots are a compact prefix. The tail is never used by a smaller layout.
CAPACITY = 4 * prod(shape(NEW))
WORKSPACE_MIB = CAPACITY*2 / 2**20


def views(flat, rows, first):
    active = 4 * prod(shape(rows))
    if (flat.shape != (CAPACITY,) or not flat.is_contiguous() or flat.element_size() != 2
            or type(first) is not int or first not in SPLITS):
        raise ValueError('unexpected E15 symmetric workspace or head split')
    sizes = (first, 14-first)
    parts = flat[:active].split([4*2*rows*h*128 for h in sizes])
    return tuple(x.view(4, 2, rows, h, 128) for h, x in zip(sizes, parts, strict=True))


def _specialize(fn, **bindings):
    # Private globals per layout, shared CUDA stream registry. Do not rebind
    # E12 globals when another request or a captured Python function still uses them.
    return FunctionType(fn.__code__, {**fn.__globals__, **bindings}, fn.__name__, fn.__defaults__)


@cache
def implementation(rows):
    layout = shape(rows)
    native = _specialize(e12_sp.attention, SHAPE=layout)
    return _specialize(e12_ce.attention, SHAPE=layout, ELEMENTS=CAPACITY//4, native=native,
                       views=lambda flat, first: views(flat, rows, first))


def attention(q, k, v, group, valid, first, overlap, scale=None):
    rows = q.shape[1]
    if (rows != rows_for(valid) or type(first) is not int or first not in (*SPLITS, 14)):
        raise ValueError('invalid E15 layout or head count')
    return implementation(rows)(q, k, v, group, valid, first, overlap, scale)
