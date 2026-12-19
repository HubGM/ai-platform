"""E15.1-3 isolated TP and SP calibration. One process per GPU, never updates the E11 cache."""
import argparse
from contextlib import ExitStack
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
if __name__ == '__main__':
    sys.path.insert(0, str(HERE))

import e9_overlay
import e11_bench
import e11_cache
import e11_tune
import e12_bench as base
import e12_overlay
import e14_copy
import e15_ce
import e15_budget
import run
import tp_bench
import ulysses_probe
from attention_probe import isolated_environment
from e15_shapes import MISSES, NEW, ROWS, SPLITS, full_layer, shape, unobserved
from report import ensure, export, load

SOURCES = (*e11_tune.FILES, *e14_copy.SOURCES, 'e15_bench.py', 'e15_ce.py', 'e15_shapes.py', 'e15_budget.py',
           'e11_tune.py', 'e12_overlay.py', 'attention_probe.py')
STAGES = ('tp', *(f'sp-{n}' for n in ROWS))
GRID = tuple(f'grid-{n}' for n in ROWS)
launch = e14_copy.private_function(
    ulysses_probe.launch, "module in ('ulysses_probe', 'qk_bench', 'tp_bench', 'e12_bench')",
    "module == 'e15_bench'")


def settings(stage, adaptive=None):
    ensure(stage in (*STAGES, *GRID), 'unexpected E15 stage')
    if stage == 'tp':
        return dict(tune=[NEW], iters=14, warmup=3, groups=tp_bench.GROUPS)
    rows = int(stage.split('-')[1])
    grid = stage in GRID
    valid = unobserved(rows) if grid else list(MISSES[rows])
    if adaptive is not None:
        ensure(not grid, 'incompatible grid and adaptive plan')
        valid = [v for v in e15_budget.verify(adaptive) if v in MISSES[rows]]
        ensure(valid, 'empty adaptive stage')
        grid = True  # E12's 7+7 with native and serial controls
    return dict(valid=valid,
                iters=30 if grid else 42, warmup=3, groups=base.GROUPS,
                splits=[7] if grid else list(SPLITS), layers=list(base.LAYERS), shape=list(shape(rows)),
                transport='ce', seed=1209, workspace_mib=e15_ce.WORKSPACE_MIB)


def timeline(events, rank, valid, name, transport):
    record = base.timeline(events, rank, valid, name, transport)
    if transport == 'ce' and name != 'native':
        record['workspace_mib'] = e15_ce.WORKSPACE_MIB
    return record


def sp_runner(rows):
    # Reuse the pinned rank checks, before/after BF16 tests, and trace collection.
    # Preserve the old E12 modules for historical replay.
    profile = e14_copy.private_function(base.profile, timeline=timeline)
    experiment = e14_copy.private_function(
        base.experiment, "operator = e12_ce if plan['transport']=='ce' else e12_sp",
        "operator = e15_ce", e15_ce=e15_ce, SIZE=shape(rows), order=e14_copy.order, profile=profile)
    return e14_copy.private_function(base.worker, experiment=experiment)


def worker(folder, rank):
    plan = load(folder/'plan.json')
    adaptive = load(folder.parent/'plan.json').get('adaptive')
    ensure(all(plan[k] == v for k, v in settings(folder.name, adaptive).items()), 'changed stage parameters')
    if folder.name == 'tp':
        with full_layer(NEW):
            tp_bench.worker(folder, rank)
    else:
        sp_runner(plan['shape'][1])(folder, rank)


def choose(summary, valid):
    """Select only fully qualified schedules. Retain 7+7 for marginal differences."""
    eligible = {int(r['name'].split('_')[1]): r['median_ms'] for r in summary
                if r['valid'] == valid and r['layer'] == 'all' and r['candidate']}
    if not eligible:
        return 14
    best = min(eligible, key=eligible.get)
    if 7 in eligible and eligible[7]-eligible[best] < e14_copy.THRESHOLD_MS:
        return 7
    return best


def sp_results(folder, ranks, plan):
    rows = plan['shape'][1]
    ensure(all(r['input_strides'] == [[rows*3584,3584,128,1]]*2 + [[rows*10752,10752,128,1]]
               for r in ranks), 'unexpected synthetic QKV layout')
    summarize = e14_copy.private_function(base.summarize, order=e14_copy.order)
    data = summarize(ranks, plan)
    for record in data['profiles']:
        rank, valid, name = (record[k] for k in ('rank', 'valid', 'name'))
        path = folder/'traces'/f'{valid}-{name}-rank{rank}.json'
        events = json.loads(path.read_bytes(), parse_float=Decimal)['traceEvents']
        # Historical E12 traces use the smaller allocation. E15 always reserves the maximum.
        parse = timeline if 'workspace_mib' in plan else base.timeline
        ensure(parse(events, rank, valid, name, 'ce') == record, 'profiler evidence mismatch')
        if name != 'native':
            h = int(name.split('_')[1])
            sizes = [int(e['args']['bytes']) for e in sorted(
                (e for e in events if e.get('ph') == 'X' and e.get('cat') == 'gpu_memcpy'
                 and 'ptop' in e['name'].lower() and e['args'].get('bytes', 0) >= 2**20),
                key=lambda e: e['ts'])]
            ensure(sizes == [2*128*rows*i for i in [h]*3+[14-h]*3+[h,14-h]], 'wrong P2P bytes')
    return {str(v): choose(data['summary'], v) for v in plan['valid']}, data


def hashes(path):
    return {k:hashlib.sha256((path/k).read_bytes()).hexdigest() for k in SOURCES}


def dependencies():
    for k, digest in e12_overlay.PINS.items():
        path = e9_overlay.LIB/'vllm_omni/diffusion'/(k+'.py')
        ensure(e14_copy.sha(path) == digest, 'changed SP upstream source '+k)
    scripts = hashes(HERE)
    ensure(all(scripts[k] == v for k, v in e14_copy.PINS.items()), 'changed E12 benchmark')
    return scripts


def plans(root):
    header = load(root/'plan.json')
    adaptive = header.get('adaptive')
    keys = {'grid', 'hashes', 'key'}
    ensure(set(header) == (keys if adaptive is None else keys|{'adaptive'})
           and type(header['grid']) is bool, 'unexpected header')
    stages = STAGES + GRID if header['grid'] else STAGES
    if adaptive is not None:
        ensure(not header['grid'], 'incompatible calibration modes')
        chosen = e15_budget.verify(adaptive)
        stages = ('tp', *(f'sp-{n}' for n in ROWS if set(chosen).intersection(MISSES[n])))
    expected = dependencies()
    ensure(header['hashes'] == hashes(root/'scripts') == expected, 'calibration source mismatch')
    gpus, topology = (root/'gpus.csv').read_text(), (root/'topology.txt').read_text()
    sources = {**{k:expected[k] for k in e11_tune.FILES}, **e9_overlay.PINS}
    key = e11_cache.fingerprint(base.ROOT, sources, gpus, topology)
    ids = {int(r.split(',')[0]):r.split(',')[1].strip() for r in gpus.splitlines()}
    ensure(header['key'] == key and len(set(ids.values())) == 4, 'calibration identity mismatch')
    return {s:dict(**settings(s, adaptive), key=key, order=base.DEVICES, uuids=[ids[i] for i in base.DEVICES])
            for s in stages}


def evaluate(folder, plan, write=False):
    preflight = load(folder/'preflight.json')
    ensure(preflight['status'] == 'PASS' and preflight['selected_gpus'] == sorted(base.DEVICES)
           and load(folder/'plan.json') == plan, 'wrong preflight or calibration plan')
    ranks = [load(folder/f'rank{i}.json') for i in range(4)]
    if folder.name == 'tp':
        entries, summary, trials = e11_bench.summarize(ranks, plan['tune'], plan['iters'])
        e11_cache._document(plan['key'], entries)
        selection = {str(NEW): entries[NEW]}
        data = dict(summary=summary, trials=trials)
    else:
        selection, data = sp_results(folder, ranks, plan)
    if write:
        for name, records in data.items():
            export(folder, name, records)
        run.write(folder/'selection.json', selection)
        run.note(folder.name, selection)
    ensure(load(folder/'selection.json') == selection, 'selection differs from rank records')
    return selection


def audit(root):
    """Derive a snapshot from every rank and original trace. Never run archived code."""
    stages = {s:evaluate(root/s, plan) for s, plan in plans(root).items()}
    return dict(**load(root/'plan.json'), tp=stages['tp'],
                sp={k:v for name in stages if name != 'tp' for k,v in stages[name].items()})


def calibrate(stack, grid, adaptive=None):
    start = time.monotonic()
    locks = e11_tune.locked(stack)
    key, _, gpus, topology = e11_tune.identity()
    root = e11_tune.OUTPUT/('e15-calibrate-'+run.stamp())
    root.mkdir()
    run.note('calibration', root)
    (root/'scripts').mkdir()
    for k in SOURCES:
        (root/'scripts'/k).write_bytes((HERE/k).read_bytes())
    (root/'gpus.csv').write_text(gpus)
    (root/'topology.txt').write_text(topology)
    header = dict(key=key, hashes=dependencies(), grid=grid)
    if adaptive is not None:
        header['adaptive'] = adaptive
    run.write(root/'plan.json', header)
    ledger = {}
    env = isolated_environment(os.environ, base.DEVICES[0])
    env.update(CUDA_VISIBLE_DEVICES='0,3,1,4', OMP_NUM_THREADS='1',
               FLASHINFER_WORKSPACE_BASE=os.environ['FLASHINFER_WORKSPACE_BASE'])
    for stage, plan in plans(root).items():
        folder = root/stage
        t0 = time.monotonic()
        ensure(not (root/'STOP').exists() and key == e11_tune.identity()[0], 'stopped or changed environment')
        folder.mkdir()
        (folder/'traces').mkdir()
        run.write(folder/'plan.json', plan)
        with (folder/'preflight.json').open('w') as log:
            subprocess.run([sys.executable, '-I', '-B', base.ROOT/'workspace/h3/preflight.py',
                            '--require-model', '--gpus', '0,1,3,4'], check=True, env=env,
                           stdout=log, timeout=30)
        t1 = time.monotonic()
        try:
            launch(folder, env, locks, 3000 if stage in GRID else 1800, module='e15_bench')
            t2 = time.monotonic()
            evaluate(folder, plan, write=True)
        except BaseException:
            ledger[stage] = dict(status='failed', elapsed_s=time.monotonic()-t0)
            run.write(root/'cost.json',dict(stages=ledger, total_s=time.monotonic()-start))
            raise
        ledger[stage] = dict(status='ok', elapsed_s=time.monotonic()-t0, workers_s=t2-t1)
        run.write(root/'cost.json',dict(stages=ledger, total_s=time.monotonic()-start))
    ensure(e11_tune.identity()[0] == key, 'changed calibration environment')
    snapshot = audit(root)
    run.write(root/'selection.json', snapshot)
    (base.ROOT/'logs/h3/perf/e15-calibrate-latest').write_text(root.name)
    run.write(root/'cost.json',dict(stages=ledger, total_s=time.monotonic()-start))
    run.note('verified', root)


if __name__ == '__main__':
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--gpu-group', choices=['numa0'])
    mode.add_argument('--audit', type=Path)
    parser.add_argument('--grid', action='store_true', help='also validate 7+7 on the other 116 prefixes')
    parser.add_argument('--adaptive', type=int, nargs=2, metavar=('FUTURE_REQUESTS','SP_SECONDS'),
                        help='plan from E14 traffic under an estimated SP calibration budget')
    args = parser.parse_args()
    if args.adaptive and (args.grid or args.audit):
        parser.error('adaptive mode is only for non-grid calibration')
    if args.grid and args.audit:
        parser.error('--audit uses the archived grid setting')
    if args.audit:
        snapshot = audit(args.audit)
        ensure(snapshot == load(args.audit/'selection.json'), 'joint selection mismatch')
        print(snapshot['tp'], snapshot['sp'])
    else:
        with ExitStack() as stack:
            calibrate(stack, args.grid, e15_budget.plan(*args.adaptive) if args.adaptive else None)
