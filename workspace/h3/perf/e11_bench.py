"""Offline E10.2/E11 search. Isolated TP2 x SP2 with real weights and synthetic activation prefixes."""
from statistics import median
import math

import e9_precision
import tp_diagnose
import tp_layer

LAYERS = (0, 24, 49)
OPTIONS = ((1, False), *((n, flag) for n in (2, 4, 8) for flag in (False, True)))


def ordered(options, i):
    shift = (i // 2) % len(options)
    rotated = options[shift:] + options[:shift]
    return rotated[::-1] if i % 2 else rotated


def benchmark(torch, dist, group, rank, plan):
    from e11_pipeline import run
    from e9_pipeline import pipeline

    records = []
    for layer in LAYERS:
        full = tp_layer.build(torch.device('cuda', rank), rank % 2, rank // 2, layer=layer)
        for tokens in plan['tune']:
            data = e9_precision.prefix(full, tokens)
            local = data.a
            pristine = data.residual.clone()

            def invoke(a, n, reuse):
                return run(a, data.residual, data.indices, data.compute, group, data.gate_mlp, n, reuse)

            data.a = local.clone()
            skip, b = pipeline(data.a, data.residual, data.indices, data.compute, group, 'torch')
            expected = data.finish(skip, b)
            del skip, b
            if not torch.isfinite(expected).all().item():
                raise ValueError('nonfinite native output')
            detail = tp_diagnose.locate(torch, data)
            first = {r['chunks']:r['stage'] for r in detail if r['first_difference']}

            def verify(option):
                n, reuse = option
                a = local.clone()
                out = invoke(a, n, reuse)
                if (out.shape != expected.shape or out.dtype != torch.bfloat16
                        or (out.data_ptr() == a.data_ptr()) != reuse
                        or not torch.equal(pristine.view(torch.int16), data.residual.view(torch.int16))):
                    raise ValueError('unexpected alias, mutated residual or invalid output')
                return int(torch.count_nonzero(out.view(torch.int16) != expected.view(torch.int16)))

            before = [verify(v) for v in OPTIONS]
            mask = torch.tensor([int(diff != 0 or n in first) for (n, _), diff in zip(OPTIONS, before)],
                                device=local.device, dtype=torch.int32)
            dist.all_reduce(mask, op=dist.ReduceOp.MAX)
            options = [v for v, fail in zip(OPTIONS, mask.tolist()) if not fail]
            if not options or options[0] != (1, False):
                raise ValueError('native comparison failed')
            trials = {v:[] for v in OPTIONS}
            for i in range(plan['warmup']):
                for option in ordered(options, i):
                    invoke(local.clone(), *option)
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            for i in range(plan['iters']):
                for option in ordered(options, i):
                    a = local.clone()
                    torch.cuda.synchronize()
                    dist.barrier()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    initial = torch.cuda.memory_allocated()
                    traffic = torch.cuda.memory_stats()['allocated_bytes.all.allocated']
                    start.record()
                    out = invoke(a, *option)
                    stop.record()
                    stop.synchronize()
                    trials[option].append(dict(iteration=i, ms=start.elapsed_time(stop),
                        peak=(torch.cuda.max_memory_allocated()-initial)/2**20,
                        allocated=(torch.cuda.memory_stats()['allocated_bytes.all.allocated']-traffic)/2**20))
                    del out, a
            for v, mismatch in zip(OPTIONS, before):
                if v in options and verify(v):
                    raise ValueError('non-repeatable tuned output')
                n, reuse = v
                records.append(dict(rank=rank, layer=layer, tokens=tokens, chunks=n, reuse=reuse,
                                    first=first.get(n, 'none'), differing=mismatch, trials=trials[v]))
            del data, local, pristine, expected
            if rank == 0:
                print('checked', layer, tokens, 'timed', options, flush=True)
        del full
    return records


def summarize(ranks, lengths, iters):
    """Aggregate slowest-rank CUDA time. Reject one differing element on any layer or rank."""
    summary, rounds, entries = [], [], {}
    observations = {(r['tokens'], r['layer'], r['rank'], r['chunks'], r['reuse']): r
                    for group in ranks for r in group}
    keys = {(n, layer, rank, c, reuse) for n in lengths for layer in LAYERS
            for rank in range(4) for c, reuse in OPTIONS}
    if (len(ranks) != 4 or any(r['rank'] != i for i, group in enumerate(ranks) for r in group)
            or set(observations) != keys or sum(map(len, ranks)) != len(keys)):
        raise ValueError('incomplete rank/shape records')
    for n in lengths:
        eligible = []
        for chunks, reuse in OPTIONS:
            times, errors, peaks, traffic, stages = [], 0, [], [], set()
            for layer in LAYERS:
                rows = [observations[n, layer, rank, chunks, reuse] for rank in range(4)]
                stages.update(r['first'] for r in rows if r['first'] != 'none')
                errors += sum(r['differing'] for r in rows)
                valid = all(not r['differing'] and r['first'] == 'none' for r in rows)
                if any(len(r['trials']) != (iters if valid else 0) for r in rows):
                    raise ValueError('unexpected timing or incomplete trials')
                for i in range(iters if valid else 0):
                    trial = [r['trials'][i] for r in rows]
                    if any(t['iteration'] != i or not all(math.isfinite(t[k]) and t[k] > 0
                           for k in ('ms','peak','allocated')) for t in trial):
                        raise ValueError('invalid CUDA timing or allocation record')
                    slowest = max(t['ms'] for t in trial)
                    peak, alloc = (max(t[k] for t in trial) for k in ('peak','allocated'))
                    times.append(slowest)
                    peaks.append(peak)
                    traffic.append(alloc)
                    rounds.append(dict(tokens=n, layer=layer, chunks=chunks, reuse=reuse,
                                       iteration=i, slowest_ms=slowest, peak_mib=peak, allocated_mib=alloc))
            exact = not errors and not stages and len(times) == iters*len(LAYERS)
            ms = float(median(times)) if exact else None
            if exact:
                eligible.append((ms, chunks, reuse, times))
            summary.append(dict(tokens=n, chunks=chunks, reuse=reuse, exact=exact,
                                first='|'.join(sorted(stages)) or 'none', differing=errors,
                                median_ms=ms, peak_mib=max(peaks) if exact else None,
                                allocated_mib=median(traffic) if exact else None))
        if not eligible or eligible[0][1] != 1:
            raise ValueError('invalid native reference')
        baseline = eligible[0]
        # Require a gain on every layer, and 1% overall, to avoid promoting marginal noise.
        qualified = [baseline]
        for candidate in eligible[1:]:
            if candidate[0] <= baseline[0]*.99 and all(
                    median(candidate[3][i:i+iters]) < median(baseline[3][i:i+iters])
                    for i in range(0, len(baseline[3]), iters)):
                qualified.append(candidate)
        ms, chunks, reuse, _ = min(qualified)
        entries[n] = dict(chunks=chunks, reuse=reuse, median_ms=ms, baseline_ms=baseline[0])
    return entries, summary, rounds
