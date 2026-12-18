"""E12.3 synthetic H3 SP2 benchmark. Four GPUs, two simultaneous NCCL groups, no model.

Run in the isolated research environment with --gpu-group numa0. Each layer
label selects an independent synthetic input seed, not a captured activation.
"""
import argparse
from contextlib import ExitStack
from datetime import timedelta
import hashlib
import math
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e11_tune
import e12_sp
import run
from attention_probe import MIB, check, isolated_environment
from report import export, load
from trace_stats import overlap
from ulysses_probe import DEVICES, GROUPS, ROOT, launch

LAYERS = (0, 24, 49)
SIZE = e12_sp.SHAPE
SPLITS = (3, 11, 4, 10, 7)


def choices(splits):
    return {'native': (14, False), **{f'{mode}_{h}': (h, mode == 'overlap') for h in splits
                                     for mode in ('serial', 'overlap')}}


def order(names, step):
    offset = step // 2 % len(names)
    return (names[offset:]+names[:offset])[::-1 if step % 2 else 1]


def timeline(events, rank, valid, name, transport="nccl"):
    ce = transport=="ce" and name!="native"
    comm, sdpa = [], []
    streams = set()
    origin = None
    for event in events:
        if event.get('ph') != 'X' or event.get('cat') not in ('kernel','gpu_memcpy'):
            continue
        args, key = event['args'], event['name'].lower()
        if event['cat']=='gpu_memcpy':
            if not ce or 'ptop' not in key:
                continue
            check(args['fromDevice']==rank==args['inDevice'] and args['toDevice']==(rank^2),
                  'invalid P2P routing in trace')
        else:
            check(args['device']==rank, 'unexpected GPU in trace')
        if origin is None:
            origin = event['ts']
        at, us = float(event['ts']-origin), float(event['dur'])
        check(math.isfinite(at+us) and us >= 0, 'invalid GPU time')
        if (not ce and 'nccl' in key) or (ce and event.get('cat')=='gpu_memcpy' and args.get('bytes',0)>=1024**2):
            group = comm
        elif 'cudnn' in key and 'sdpa' in key:
            group = sdpa
        else:
            continue
        group.append((at, at+us))
        streams.add(args['stream'])
    comm.sort()
    sdpa.sort()
    count = 1 if name == 'native' else 2
    check(comm and len(sdpa) >= count, 'missing transfer or cuDNN SDPA kernels')
    # Only attribute directions when the trace has one kernel per collective.
    incoming = outgoing = None
    if ce:
        check(len(comm)==8, 'expected eight P2P writes')
        incoming = overlap(comm[:6],sdpa)['shared_ms']
        outgoing = overlap(comm[6:],sdpa)['shared_ms']
    elif not ce and len(comm) == 4*count:
        incoming = overlap(comm[:3*count], sdpa)['shared_ms']
        outgoing = overlap(comm[3*count:], sdpa)['shared_ms']
    both = overlap(comm, sdpa)
    if ce:
        return dict(rank=rank, valid=valid, name=name, nccl_kernels=0, sdpa_kernels=len(sdpa),
                    streams=len(streams), nccl_ms=0., sdpa_ms=both['non_nccl_ms'],
                    shared_ms=both['shared_ms'], overlap_pct=both['overlap_pct'],
                    nccl_outside_sdpa_ms=0., input_shared_ms=incoming, output_shared_ms=outgoing,
                    copy_events=len(comm),copy_ms=both['nccl_ms'],workspace_mib=544.25)
    return dict(rank=rank, valid=valid, name=name, nccl_kernels=len(comm), sdpa_kernels=len(sdpa),
                streams=len(streams), nccl_ms=both['nccl_ms'], sdpa_ms=both['non_nccl_ms'],
                shared_ms=both['shared_ms'], overlap_pct=both['overlap_pct'],
                nccl_outside_sdpa_ms=both['nccl_only_ms'], input_shared_ms=incoming,
                output_shared_ms=outgoing,copy_events=0,copy_ms=0.,workspace_mib=0.)


def profile(torch, folder, rank, valid, name, call, store, transport):
    import ijson
    path = folder/'traces'/f'{valid}-{name}-rank{rank}.json'
    activity = torch.profiler.ProfilerActivity
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[activity.CPU, activity.CUDA]) as capture:
        # No NCCL barrier in the profile. Ensure all profilers are ready.
        store.set(f'{valid}/{name}/{rank}', '1')
        store.wait([f'{valid}/{name}/{i}' for i in range(4)])
        call(name)
        torch.cuda.synchronize()
    capture.export_chrome_trace(str(path))
    with path.open('rb') as src:
        return timeline(ijson.items(src, 'traceEvents.item'), rank, valid, name, transport)


def experiment(torch, dist, folder, plan, pg, rank):
    variants = choices(plan['splits'])
    import e12_ce
    operator = e12_ce if plan['transport']=='ce' else e12_sp
    packed = torch.empty((SIZE[1], 3, *SIZE[2:]), device='cuda', dtype=torch.bfloat16)
    inputs = (torch.empty(SIZE, device='cuda', dtype=torch.bfloat16),
              torch.empty(SIZE, device='cuda', dtype=torch.bfloat16), packed[:, 2].unsqueeze(0))
    trials, checks, profiles = [], [], []
    store = dist.FileStore(str(folder/'trace-store'), 4)
    store.set_timeout(timedelta(seconds=120))
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for valid in plan['valid']:
        def call(name):
            return operator.attention(*inputs, pg, valid, *variants[name])

        def refresh(layer):
            gen = torch.Generator(device='cuda').manual_seed(plan['seed'] + 4*layer + rank)
            for x in inputs:
                x.normal_(generator=gen)

        def compare(names, layer, phase):
            ref = call('native')
            check(torch.isfinite(ref).all().item(), 'nonfinite baseline')
            for name in names:
                out = call(name)
                check(out.shape == ref.shape == SIZE and out.dtype == ref.dtype == torch.bfloat16,
                      'invalid output')
                bits = int((out.view(torch.int16) != ref.view(torch.int16)).sum())
                checks.append(dict(valid=valid, layer=layer, name=name, rank=rank, phase=phase,
                                   differing=bits, finite=bool(torch.isfinite(out).all())))
                del out

        # All ranks remove an inexact split and its control together, even
        # if only one peer or only one of the synthetic cases exhibits drift.
        for layer in LAYERS:
            refresh(layer)
            compare(variants, layer, 'before')
        run.write(folder/f'checks{rank}.json', checks)
        mask = torch.tensor([int(any(r['valid'] == valid and r['name'] == name and
                          (r['differing'] or not r['finite']) for r in checks)) for name in variants],
                            dtype=torch.int32, device='cuda')
        dist.all_reduce(mask, op=dist.ReduceOp.MAX)
        failed = {variants[name][0] for name, fail in zip(variants, mask.tolist(), strict=True) if fail}
        check(14 not in failed, 'non-repeatable native output')
        names = [name for name, (h, _) in variants.items() if h not in failed]
        if rank == 0:
            print('valid', valid, 'eligible', names, flush=True)
        for layer in LAYERS:
            refresh(layer)
            for step in range(plan['warmup']):
                for name in order(names, step):
                    call(name)
            for step in range(plan['iters']):
                for position, name in enumerate(order(names, step)):
                    torch.cuda.synchronize()
                    dist.barrier()
                    torch.cuda.synchronize()
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start.record()
                    output = call(name)
                    end.record()
                    end.synchronize()
                    trials.append(dict(valid=valid, layer=layer, name=name, step=step, position=position,
                                       ms=start.elapsed_time(end),
                                       peak_mib=(torch.cuda.max_memory_allocated()-base)/MIB))
                    del output
            compare(names, layer, 'after')
            if rank == 0:
                print('timed', valid, layer, flush=True)
        run.write(folder/f'timed{rank}.json', trials)
        # Separate, warmed-up capture for the synthetic layer-24 input.
        refresh(24)
        for name in names:
            call(name)
            profiles.append(profile(torch, folder, rank, valid, name, call, store, plan['transport']))
    run.write(folder/f'rank{rank}.json', dict(rank=rank, gpu=DEVICES[rank], torch=torch.__version__,
              nccl=torch.cuda.nccl.version(), cudnn=torch.backends.cudnn.version(),
              input_strides=[x.stride() for x in inputs], checks=checks, profiles=profiles, trials=trials))


def worker(folder, rank):
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    plan = load(folder/'plan.json')
    props = torch.cuda.get_device_properties(rank)
    check(torch.cuda.device_count() == 4 and str(props.uuid).lower().removeprefix('gpu-') ==
          plan['uuids'][rank].lower().removeprefix('gpu-'), 'CUDA device mismatch')
    deadline = timedelta(seconds=120)
    dist.init_process_group('nccl', init_method=(folder/'store').as_uri(), rank=rank,
                            world_size=4, timeout=deadline, device_id=torch.device('cuda', rank))
    try:
        for members in GROUPS:
            group = dist.new_group(members, timeout=deadline)
            if rank in members:
                pg = group
        check(dist.get_process_group_ranks(pg) == GROUPS[rank % 2], 'SP group mismatch')
        check(torch.cuda.can_device_access_peer(rank, rank ^ 2), 'missing SP peer access')
        with torch.no_grad():
            experiment(torch, dist, folder, plan, pg, rank)
        if plan['transport']=='ce':
            from vllm_omni.diffusion.distributed import a2a_permute as ce
            torch.cuda.synchronize()
            dist.barrier()
            ce.clear_a2a_permute_workspaces()
    finally:
        dist.destroy_process_group()


def summarize(rows, plan):
    """Reject partial results; pair all four ranks before computing medians."""
    variants = choices(plan['splits'])
    check([r['rank'] for r in rows] == list(range(4)) and [r['gpu'] for r in rows] == DEVICES,
          'missing rank or incorrect order')
    checks, profiles, trials, summary = [], [], [], []
    times = {}
    for rank, row in enumerate(rows):
        check(all(x['rank'] == rank for k in ('checks', 'profiles') for x in row[k]),
              'inconsistent rank')
        checks.extend(row['checks'])
        profiles.extend(row['profiles'])
        for t in row['trials']:
            check(all(math.isfinite(t[k]) and t[k] > 0 for k in ('ms', 'peak_mib')), 'invalid timing')
            key = t['valid'], t['layer'], t['name'], t['step'], t['position'], rank
            check(key not in times, 'duplicate timing')
            times[key] = t
    expected_checks, expected_profiles = set(), set()
    for valid in plan['valid']:
        failed = {variants[c['name']][0] for c in checks if c['valid'] == valid and c['phase'] == 'before'
                  and (c['differing'] or not c['finite'])}
        names = [name for name, (h, _) in variants.items() if h not in failed]
        check('native' in names, 'invalid native comparison')
        for rank in range(4):
            expected_profiles.update((rank, valid, name) for name in names)
            for phase, modes in [('before', variants), ('after', names)]:
                expected_checks.update((rank, valid, layer, name, phase) for layer in LAYERS for name in modes)
        for layer in LAYERS:
            for step in range(plan['iters']):
                for position, name in enumerate(order(names, step)):
                    batch = [times.pop((valid, layer, name, step, position, r), None) for r in range(4)]
                    check(all(batch), 'missing timing or unexpected schedule')
                    slow = max(range(4), key=lambda r: batch[r]['ms'])
                    trials.append(dict(valid=valid, layer=layer, step=step, position=position, name=name,
                                       slowest_rank=slow, slowest_ms=batch[slow]['ms'],
                                       peak_mib=max(t['peak_mib'] for t in batch)))
    check(not times, 'extra timing records')
    check(len(expected_checks) == len(checks) and
          {(c['rank'], c['valid'], c['layer'], c['name'], c['phase']) for c in checks} == expected_checks,
          'incomplete numerical comparisons')
    check(all(type(c['differing']) is int and c['differing'] >= 0 and type(c['finite']) is bool and
              (c['phase'] == 'before' or (not c['differing'] and c['finite'])) for c in checks),
          'non-repeatable output or invalid comparison')
    check(len(profiles) == len(expected_profiles) and
          {(t['rank'], t['valid'], t['name']) for t in profiles} == expected_profiles, 'incomplete trace')
    for valid in plan['valid']:
        for layer in (*LAYERS, 'all'):
            group = [t for t in trials if t['valid'] == valid and (layer == 'all' or t['layer'] == layer)]
            names = list(dict.fromkeys(t['name'] for t in group))
            m = {name: median(t['slowest_ms'] for t in group if t['name'] == name) for name in names}
            for name in names:
                h, _ = variants[name]
                serial = 'native' if h == 14 else f'serial_{h}'
                prof = [p for p in profiles if p['name'] == name and p['valid'] == valid]
                summary.append(dict(valid=valid, layer=layer, name=name, median_ms=m[name],
                    native_saved_ms=m['native']-m[name], serial_saved_ms=m[serial]-m[name],
                    peak_mib=max(t['peak_mib'] for t in group if t['name'] == name),
                    trace_min_shared_ms=min(p['shared_ms'] for p in prof)))
    for row in summary:
        peers = [r for r in summary if r['name'] == row['name'] and r['valid'] == row['valid']]
        row['candidate'] = (row['name'].startswith('overlap_') and plan['iters'] >= 30
                            and row['trace_min_shared_ms'] > 0 and
                            all(r['native_saved_ms'] >= 3.21 and r['serial_saved_ms'] > 0 for r in peers))
    return dict(summary=summary, trials=trials, profiles=profiles, checks=checks)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-group', choices=['numa0'], required=True)
    parser.add_argument('--valid', type=int, nargs='+', default=[39777], choices=(39777, 39804, 39808))
    parser.add_argument('--splits', type=int, nargs='+', default=list(SPLITS), choices=SPLITS)
    parser.add_argument('--transport', choices=('ce','nccl'),default='nccl')
    parser.add_argument('--iters', type=int, default=30)
    parser.add_argument('--warmup', type=int, default=3)
    args = parser.parse_args()
    if (not 2 <= args.iters <= 60 or args.iters % 2 or not 1 <= args.warmup <= 10
            or len(set(args.valid)) != len(args.valid) or len(set(args.splits)) != len(args.splits)):
        parser.error('expected even 2..60 timings, 1..10 warmups, unique lengths and splits')
    with ExitStack() as stack:
        locks = e11_tune.locked(stack)
        key, _, gpus, topology = e11_tune.identity()
        env = isolated_environment(os.environ, DEVICES[0])
        env.update(CUDA_VISIBLE_DEVICES='0,3,1,4', OMP_NUM_THREADS='1',
                   FLASHINFER_WORKSPACE_BASE=os.environ['FLASHINFER_WORKSPACE_BASE'])
        folder = e11_tune.OUTPUT/('e12sp-'+run.stamp())
        folder.mkdir()
        print(folder, flush=True)
        with (folder/'preflight.json').open('w') as out:
            subprocess.run([sys.executable, '-I', '-B', ROOT/'workspace/h3/preflight.py',
                            '--gpus', '0,1,3,4'], check=True, env=env, stdout=out, timeout=30)
        (folder/'traces').mkdir()
        (folder/'scripts').mkdir()
        (folder/'gpus.csv').write_text(gpus)
        (folder/'topology.txt').write_text(topology)
        ids = {int(r.split(',')[0]):r.split(',')[1].strip() for r in gpus.splitlines()}
        hashes = {}
        for name in ['e12_bench.py', 'e12_ce.py', 'e12_sp.py', 'ulysses_probe.py', 'trace_stats.py']:
            data = (HERE/name).read_bytes()
            (folder/'scripts'/name).write_bytes(data)
            hashes[name] = hashlib.sha256(data).hexdigest()
        plan = dict(**vars(args), order=DEVICES, groups=GROUPS, uuids=[ids[i] for i in DEVICES],
                    shape=SIZE, seed=1209, layers=LAYERS, hashes=hashes, key=key,
                    note='Synthetic BF16 QKV. Layer labels are seed offsets only. No model weights.')
        run.write(folder/'plan.json', plan)
        launch(folder, env, locks, 900, module='e12_bench')
        check(key == e11_tune.identity()[0] and all(
              hashlib.sha256((HERE/name).read_bytes()).hexdigest() == h for name, h in hashes.items()),
              'environment or source changed during benchmark')
        data = summarize([load(folder/f'rank{i}.json') for i in range(4)], plan)
        for name, records in data.items():
            export(folder, name, records)
        for summary in data['summary']:
            if summary['layer'] == 'all':
                print(summary)
        (ROOT/'logs/h3/perf/e12sp-latest').write_text(folder.name)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
