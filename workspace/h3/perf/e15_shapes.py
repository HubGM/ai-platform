"""E15 research shapes. No new length enters a service by being listed here."""
from contextlib import contextmanager

ROWS = (19904, 19936)
NEW = ROWS[-1]
# Measured E14 fallback lengths, grouped by the per-rank padded row count.
MISSES = {19904: (39805, 39806), 19936: (39815, 39825, 39826, 39827, 39828, 39848, 39851, 39855)}
SPLITS = (6, 7, 8)
ORIGINAL = (39777, 39804)


def unobserved(rows):
    shape(rows)
    return [v for v in range(2*rows-63, 2*rows+1) if v not in (*MISSES[rows], *ORIGINAL)]


def rows_for(valid):
    if type(valid) is not int or not 1 < valid <= 2*65536:
        raise ValueError('expected one positive K/V prefix')
    return ((valid+63)//64)*32


def shape(rows):
    if type(rows) is not int or rows not in ROWS:
        raise ValueError('unverified padded shape')
    return (1, rows, 28, 128)


def check_layer(data, rows):
    import torch
    if (data.meta['tokens'] != rows or data.a.shape != (rows, 5376)
            or data.residual.shape != data.a.shape or data.indices.shape != (rows,)
            or data.a.dtype != torch.bfloat16 or data.residual.dtype != data.a.dtype
            or data.indices.dtype != torch.long or not data.a.is_contiguous()):
        raise ValueError('short or malformed TP fixture')


@contextmanager
def full_layer(rows):
    """Private, single-threaded benchmark process only. Allocate before taking any prefixes."""
    import tp_layer
    shape(rows)
    original, build = tp_layer.TOKENS, tp_layer.build

    def checked(*args, **kwargs):
        data = build(*args, **kwargs)
        check_layer(data, rows)
        return data

    tp_layer.TOKENS, tp_layer.build = rows, checked
    try:
        yield checked
    finally:
        tp_layer.TOKENS, tp_layer.build = original, build
