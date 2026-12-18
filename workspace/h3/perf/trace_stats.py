"""Offline, per-rank GPU kernel overlap for a verified hot-request capture."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys


def merged(intervals):
    """Union of half-open intervals across all CUDA streams on ONE device."""
    result = []
    for start, stop in sorted(intervals):
        if not result or result[-1][1] < start:
            result.append((start, stop))
        elif stop > result[-1][1]:
            result[-1] = result[-1][0], stop
    return result


def length(intervals):
    return math.fsum(b-a for a, b in intervals)


def overlap(comm, other):
    a, b = merged(comm), merged(other)
    if not (a or b):
        raise ValueError('no GPU kernels in interval')
    union = merged(a+b)
    span = union[-1][1] - union[0][0]
    busy, nccl, rest = length(union), length(a), length(b)
    shared = max(0, nccl + rest - busy)
    times = dict(span=span, busy=busy, gap=span-busy, nccl=nccl, non_nccl=rest,
                 shared=shared, nccl_only=nccl-shared)
    return {**{k+'_ms':round(v/1000, 4) for k,v in times.items()},
            'overlap_pct':round(shared*100/nccl, 4) if nccl else None}


def summarize(events, rank, devices=None, clock=None):
    groups, collectives, stages = defaultdict(list), defaultdict(list), defaultdict(list)
    comm, other, send_recv = [], [], []
    sdpa = []
    calls, durations, host = Counter(), Counter(), Counter()
    graph_ids, launches = Counter(), Counter()
    streams = {'nccl':Counter(),'other':Counter()}
    for ev in events:
        if ev.get('ph') != 'X':
            continue
        name = ev.get('name', '')
        if ev.get('cat') != 'kernel':
            if (ev.get('cat') in ('cuda_runtime','cuda_driver') and
                    name.lower().startswith(('cudagraphlaunch','cugraphlaunch'))):
                launches[name] += 1
            if name.lower().startswith(('nccl:', 'c10d::')):
                host[name] += 1
            if ev.get('cat') == 'user_annotation' and name in ('pipeline_forward', 'diffusion_forward'):
                stages[name].append(float(ev['dur'])/1000)
            continue
        if ev.get('args', {}).get('device') != rank:
            raise ValueError(f'kernel on wrong or missing CUDA device for rank {rank}')
        start, dur = float(ev['ts']), float(ev['dur'])
        if not name or not math.isfinite(start+dur) or dur < 0:
            raise ValueError('invalid CUDA event')
        if dur == 0:
            continue
        key = name.lower()
        segment = start, start+dur
        # Old captures may lack graph metadata. Missing is not evidence of
        # eager execution. Count runtime/driver calls separately from kernels.
        gid = ev['args'].get('graph id')
        graph_ids['unknown' if type(gid)!=int or gid<0 else 'nonzero' if gid else 'zero'] += 1
        streams['nccl' if 'nccl' in key else 'other'][str(ev['args'].get('stream','unknown'))] += 1
        if 'nccl' in key:
            comm.append(segment)
            groups[name].append(segment)
            # A SendRecv kernel alone does not identify the collective.
            args = ev['args']
            if 'Collective name' in args:
                ranks = args.get('Process Group Ranks', [])
                ranks = json.loads(ranks) if isinstance(ranks,str) else ranks
                if ranks and (rank not in ranks or len(ranks) != args.get('Group size',len(ranks))):
                    raise ValueError('inconsistent collective membership')
                group = (args['Collective name'], tuple(ranks), args.get('dtype'),
                         args.get('In msg nelems'), args.get('Out msg nelems'))
                collectives[group].append(segment)
            if 'sendrecv' in key:
                send_recv.append(segment)
        else:
            other.append(segment)
            if 'cudnn' in key and 'sdpa' in key:
                sdpa.append(segment)
        calls[name] += 1
        durations[name] += dur
    if not comm or not other:
        raise ValueError('expected both NCCL and other kernels')
    top = [dict(name=k[:250], count=calls[k], sum_ms=round(v/1000, 4))
           for k,v in durations.most_common(15)]
    nccl = [dict(name=k[:250], count=len(v), union_ms=round(length(merged(v))/1000, 4))
            for k,v in sorted(groups.items())]
    summary = dict(rank=rank, kernels=len(comm)+len(other), nccl_kernels=len(comm),
                   full=overlap(comm, other), nccl=nccl, top_by_sum=top, host_calls=host)
    summary['cuda_graph'] = dict(kernel_ids={k:graph_ids[k] for k in ('zero','nonzero','unknown')},
                                 launch_api_calls=dict(launches))
    summary['kernel_streams'] = streams
    if clock:
        base, start, end = clock
        first = base + min(min(comm)[0], min(other)[0])/1e6
        last = base + max(b for _,b in comm+other)/1e6
        if not start <= first < last <= end:
            raise ValueError('GPU trace outside measured request')
        summary['request_to_first_kernel_ms'] = round(1000*(first-start),3)
        summary['last_kernel_to_download_ms'] = round(1000*(end-last),3)
    summary['cpu_annotations_ms'] = {k:[round(t,4) for t in v] for k,v in stages.items()}
    summary['cudnn_sdpa'] = dict(count=len(sdpa), union_ms=round(length(merged(sdpa))/1000,4))
    rows = []
    for (kind,ranks,dtype,n_in,n_out),segments in collectives.items():
        rows.append(dict(kind=kind, ranks=list(ranks), dtype=dtype, input_elements=n_in,
                         output_elements=n_out, gpus=[devices[i] for i in ranks] if devices else None,
                         count=len(segments), union_ms=round(length(merged(segments))/1000,4)))
    summary['collectives'] = sorted(rows,key=lambda row:-row['union_ms'])
    if send_recv:
        # Descriptive sub-window only. No assumption about which model stage owns it.
        lo, hi = min(a for a,_ in send_recv), max(b for _,b in send_recv)
        def clipped(intervals):
            return [(max(a,lo),min(b,hi)) for a,b in intervals if a < hi and b > lo]
        summary['first_to_last_sendrecv'] = overlap(clipped(comm), clipped(other))
    return summary


def analyze(folder):
    import ijson
    capture = json.loads((folder/'capture.json').read_text())
    timing = json.loads((folder/'bowl/timing.json').read_text())
    mapping = json.loads((folder/'rank.json').read_text())
    devices = mapping['order']
    entries = sorted(capture['traces'], key=lambda row:row['rank'])
    if (not capture['ok'] or not mapping['ok'] or len(set(devices)) != 4 or capture['job'] != timing['job'] or
            [row['rank'] for row in entries] != list(range(4)) or
            [row['gpu'] for row in entries] != devices):
        raise ValueError('inconsistent trace or rank mapping')
    rows = []
    for entry in entries:
        path = (folder/entry['file']).resolve()
        if not path.is_relative_to((folder/'traces').resolve()):
            raise ValueError('unexpected trace location')
        with path.open('rb') as f:
            if (os.fstat(f.fileno()).st_size != entry['size_bytes'] or
                    hashlib.file_digest(f, 'sha256').hexdigest() != entry['sha256']):
                raise ValueError('trace integrity failure')
            f.seek(0)
            base_ns = next(ijson.items(f, 'baseTimeNanoseconds'), None)
            if not base_ns:
                raise ValueError('missing profiler clock base')
            f.seek(0)
            clock = (base_ns/1e9, timing['start_epoch'], timing['end_epoch'])
            row = summarize(ijson.items(f, 'traceEvents.item'), entry['rank'], devices, clock)
        rows.append(dict(gpu=entry['gpu'], **row))
    return dict(shot=capture['shot'], ranks=rows)


def check_request(folder, source):
    """Validate both clips and telemetry for the timed windows, not startup."""
    import quality
    import telemetry

    order = json.loads((folder/'rank.json').read_text())['order']
    devices = telemetry.read(source, order)
    records = {}
    for shot in ('warm1', 'bowl'):
        timing = json.loads((folder/shot/'timing.json').read_text())
        clip = quality.inspect(folder.parent, folder.name, shot)
        if not clip['ok']:
            raise ValueError(f"{shot}: {clip['issues']}")
        detail, metrics = telemetry.summarize(devices, timing)
        busy = [r[0] for series in devices.values() for r in series
                if timing['start_epoch'] <= r[0] <= timing['end_epoch'] and r[2] >= 50]
        metrics['last_busy_to_download_s'] = round(timing['end_epoch']-max(busy),3) if busy else None
        metrics.update({k:timing.get(k) for k in ('api_s','engine_s','encode_s')})
        records[shot] = dict(clip=clip, devices=detail, metrics=metrics)
    return records


def compare_control(folder, control, original):
    """Check same physical devices, model revision, request and launch except profiling."""
    import quality

    def load(path):
        return json.loads(path.read_text())

    a, b = [load(p/'config.json') for p in (folder, control)]
    if (not a['trace'] or b['trace'] or not load(control.parent/'plan.json').get('control') or
            a['cmd'][:a['cmd'].index('--middleware')] != b['cmd'] or
            any(a[k] != b[k] for k in ('order','policy','variant','gpu_group'))):
        raise ValueError('expected corresponding non-profiled control')
    for p in (folder, control):
        if load(p/'rank.json')['order'] != [int(gpu) for gpu in a['order'].split(',')]:
            raise ValueError('rank assignment differs from launch')
    versions = [load(p.parent/'versions.json') for p in (folder, control)]
    if ((folder/'devices.csv').read_bytes() != (control/'devices.csv').read_bytes() or
            any(versions[0][k] != versions[1][k] for k in ('packages','model_revision'))):
        raise ValueError('hardware, model or packages differ')
    checks = check_request(control, control/'telemetry.csv')
    for shot in checks:
        row = dict(checks[shot]['clip'],path=str((control/shot/'h3.mp4').resolve()))
        ref = dict(original[shot]['clip'],path=str((folder/shot/'h3.mp4').resolve()))
        quality.compare(folder, row, ref)
        if not row['ok'] or not row['vs_default']['request_equal']:
            raise ValueError(f"control request or comparison failed: {shot}")
        checks[shot]['vs_trace'] = row['vs_default']
    return checks


if __name__ == '__main__':
    os.umask(0o077)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='trace run A-default folder')
    parser.add_argument('--telemetry', type=Path, help='override nvidia-smi CSV for the request window')
    parser.add_argument('--control', type=Path, help='matching non-profiled A-default folder')
    args = parser.parse_args()
    result = analyze(args.folder)
    result['checks'] = check_request(args.folder, args.telemetry or args.folder/'telemetry.csv')
    if args.control:
        result['control'] = compare_control(args.folder, args.control, result['checks'])
        result['control_run'] = args.control.parent.name
    (args.folder/'overlap.json').write_text(json.dumps(result,indent=2)+'\n')
    for row in result['ranks']:
        print('GPU', row['gpu'], row['full'])
