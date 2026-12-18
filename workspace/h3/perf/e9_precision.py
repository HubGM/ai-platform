"""E9.2 offline layer diagnosis on the row counts actually observed during video generation.

Use identical prefixes of the E7/E8 synthetic activations to vary only the GEMM
row count. The main checkpoint, FrameTurbo4 factors and TP reductions are real.
"""
from copy import copy

from e9_pipeline import pipeline
import tp_diagnose
import tp_layer

LAYERS = (0, 24, 49)


def validate(lengths):
    if (not lengths or len(lengths) > 16 or len(set(lengths)) != len(lengths)
            or any(type(n) is not int or n < 32 or n > tp_layer.TOKENS or n % 32 for n in lengths)):
        raise ValueError('expected distinct measured SP row counts, multiples of 32 up to 19904')


def prefix(full, tokens):
    data = copy(full)
    data.indices = full.indices[:tokens]
    data.residual = full.residual[:tokens]
    data.a = full.a[:tokens]
    return data


def differences(torch, reference, actual):
    counts = {}
    for stage, x, y in zip(('a', 'skip', 'b', 'final'), reference, actual, strict=True):
        if x.shape != y.shape or x.dtype != torch.bfloat16 or y.dtype != x.dtype:
            raise ValueError('unexpected comparison shape or dtype')
        if not bool(torch.isfinite(x).all() & torch.isfinite(y).all()):
            raise ValueError('nonfinite tensor')
        counts[stage] = int((x.view(torch.int16) != y.view(torch.int16)).sum())
    return counts


def diagnose(torch, pg, rank, lengths):
    validate(lengths)
    rows = []
    for layer in LAYERS:
        full = tp_layer.build(torch.device('cuda', rank), rank%2, rank//2, layer=layer)
        for n in lengths:
            data = prefix(full, n)
            local = data.a

            def apply(mode):
                a = local.clone()
                skip, b = pipeline(a, data.residual, data.indices, data.compute, pg, mode)
                return a, skip, b, data.finish(skip, b)

            ref = apply('torch')
            data.a = ref[0]  # Already summed by the whole-block reference.
            detail = tp_diagnose.locate(torch, data)
            record = dict(layer=layer, rank=rank, tokens=n)
            for chunks in (2, 4, 8):
                first = [d for d in detail if d['chunks'] == chunks and d['first_difference']]
                record[f'first_{chunks}'] = first[0]['stage'] if first else 'none'
                record[f'different_{chunks}'] = first[0]['bits_differ'] if first else 0
            serial = apply('serial4')
            for key, count in differences(torch, ref, serial).items():
                record['split_'+key] = count
            for mode in ('single4', 'dual4'):
                counts = differences(torch, serial, apply(mode))
                record[mode+'_vs_serial'] = sum(counts.values())
            rows.append(record)
            del ref, serial, local, data
        del full
    return rows


def checked_table(rows, lengths):
    validate(lengths)
    expected = {(layer, rank, n) for layer in LAYERS for rank in range(4) for n in lengths}
    if len(rows) != len(expected) or {(r['layer'], r['rank'], r['tokens']) for r in rows} != expected:
        raise ValueError('incomplete multi-shape checks')
    for row in rows:
        if row['single4_vs_serial'] or row['dual4_vs_serial']:
            raise ValueError('wait placement changed the result')
    return sorted(rows, key=lambda r: (r['tokens'], r['layer'], r['rank']))
