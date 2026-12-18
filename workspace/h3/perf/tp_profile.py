"""E7/E8 per-rank GPU kernel overlap. Keep these captures separate from timed trials."""
import math
import re

from trace_stats import length, overlap


def _gemm(symbol):
    # BF16 CUTLASS (E5) and alternative cuBLAS kernels selected for smaller M.
    key = symbol.lower()
    if 'implicit_gemm' in key:  # convolution in full-model traces
        return False
    return (key.startswith(('void cutlass::', 'cutlass_', 'ampere_', 'sm80_', 'sm90_', 'sm120_'))
            and 'gemm' in key) or key.startswith(('nvjet_', 'void cublaslt::gemm'))


def summarize(events, rank, name):
    """Reduce a single CUDA device's kernel intervals to a flat public row.

    Both overlap percentages use the NCCL *union* as denominator. GPU overlap
    can include communication waits, so it cannot establish latency savings.
    """
    nccl, other, gemm = [], [], []
    streams = {key:set() for key in ('nccl','non_nccl','gemm')}
    allreduces = 0
    origin = None
    for event in events:
        if event.get('ph') != 'X' or event.get('cat') != 'kernel':
            continue
        args = event.get('args',{})
        stream, symbol = args.get('stream'), event.get('name')
        if (args.get('device') != rank or type(stream) != int or stream < 0
                or not isinstance(symbol,str) or not symbol):
            raise ValueError('invalid kernel device, stream or symbol')
        if origin is None:
            origin = event['ts']
        # ijson keeps absolute timestamps as decimals. Subtract first.
        start, dur = float(event['ts'] - origin), float(event['dur'])
        if not math.isfinite(start+dur) or dur < 0:
            raise ValueError('invalid GPU time')
        if not dur:
            continue
        times = start, start+dur
        if symbol.lower().startswith('nccl'):
            nccl.append(times)
            streams['nccl'].add(stream)
            allreduces += ('allreduce' in symbol.lower() or args.get('Collective name')=='allreduce')
        else:
            other.append(times)
            streams['non_nccl'].add(stream)
            if _gemm(symbol):
                gemm.append(times)
                streams['gemm'].add(stream)
    if not nccl or not gemm:
        raise ValueError('expected both NCCL and GEMM kernels in the capture')

    full = overlap(nccl, other)
    matrix = overlap(nccl, gemm)
    row = dict(rank=rank, name=name, **full, allreduce_kernels=allreduces,
               gemm_ms=matrix['non_nccl_ms'], gemm_shared_ms=matrix['shared_ms'],
               gemm_overlap_pct=matrix['overlap_pct'])
    for key, intervals in [('nccl',nccl),('non_nccl',other),('gemm',gemm)]:
        row[key+'_sum_ms'] = round(length(intervals)/1000,4)
        row[key+'_kernels'] = len(intervals)
        row[key+'_streams'] = '|'.join(map(str,sorted(streams[key])))
    return row


def analyze(path, rank, name):
    """Stream even full H3 Chrome traces without loading CPU events in memory."""
    import ijson
    with path.open('rb') as f:
        return summarize(ijson.items(f,'traceEvents.item'),rank,name)


def profile(torch, folder, rank, name, fn, ready=None):
    """Capture one warmed-up call. Optional ready() must synchronize on CPU only."""
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',name) or rank not in range(4):
        raise ValueError('invalid profile identifier')
    directory = folder/'traces'
    directory.mkdir(mode=0o700,exist_ok=True)
    path = directory/f'{name}-rank{rank}.json'
    if path.exists():
        raise FileExistsError(path)
    activity = torch.profiler.ProfilerActivity
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[activity.CPU,activity.CUDA]) as capture:
        if ready is not None:
            ready()
        fn()
        torch.cuda.synchronize()
    capture.export_chrome_trace(str(path))
    return analyze(path,rank,name)
