"""Find the first local BF16 divergence after TP reduction A, before reduction B.

Run separately from timing. The caller supplies a TP-summed data.a. After the
first mismatch downstream stages include any propagated numerical differences.
"""
import math


def _steps(torch, data, rows):
    def project(name, layer, x):
        y = torch.nn.functional.linear(x, layer.w)
        # Consumers must inspect this tensor before the in-place LoRA update.
        yield name + '_base', y
        for i, (part, b) in enumerate(zip(y.chunk(len(layer.bs), -1), layer.bs, strict=True)):
            shrink = x @ layer.a.t()
            yield f'{name}_shrink{i}', shrink
            torch.addmm(part, shrink, b.t(), out=part)
        yield name + '_lora', y
        return y

    skip, h = data.gate_norm(data.residual[rows], data.gate_msa, data.a[rows], data.norm,
                             data.shift_mlp, data.scale_mlp, data.indices[rows], 1e-5)
    yield 'skip', skip
    yield 'gate_norm', h
    hidden = yield from project('fc1', data.fc1, h)
    act = data.act(hidden)
    yield 'act', act
    yield from project('fc2', data.fc2, act)


def locate(torch, data):
    """Return one flat record per chunk count and stage. No GPU collectives."""
    n = len(data.a)
    if not n or n % 8:
        raise ValueError('expected a nonempty multiple of eight token rows')
    result = []
    with torch.inference_mode():
        # Clone before addmm overwrites each base projection. Keep only one
        # full reference and process every other shape one chunk at a time.
        reference = {k: x.clone() if k.endswith('_base') else x
                     for k, x in _steps(torch, data, slice(None))}
        for chunks in (2, 4, 8):
            counts = {name: [] for name in reference}
            maxima = {name: [] for name in reference}
            size = n // chunks
            for start in range(0, n, size):
                rows = slice(start, start + size)
                for stage, y in _steps(torch, data, rows):
                    x = reference[stage][rows]
                    if x.shape != y.shape or x.dtype != torch.bfloat16 or y.dtype != x.dtype:
                        raise ValueError('unexpected diagnostic tensor at ' + stage)
                    # Limit temporary FP32 difference tensors to 512 rows.
                    for a, b in zip(x.split(512), y.split(512), strict=True):
                        counts[stage].append((a.view(torch.int16) != b.view(torch.int16)).sum())
                        maxima[stage].append((a.float() - b.float()).abs().amax())
            diverged = False
            for name, ref in reference.items():
                count = int(torch.stack(counts[name]).sum())
                peak = float(torch.stack(maxima[name]).amax())
                if not math.isfinite(peak):
                    raise ValueError('nonfinite diagnostic difference at ' + name)
                result.append(dict(chunks=chunks, stage=name, elements=ref.numel(),
                                   bits_differ=count, max_abs=peak,
                                   first_difference=count > 0 and not diverged))
                diverged |= count > 0
    return result
