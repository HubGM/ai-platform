"""E14.2 SP2 copy order experiment on GPUs 0,3,1,4. Synthetic BF16 inputs only.

bin/with-h3-research envs/h3-research/bin/python -I -B -u workspace/h3/perf/e14_copy.py --gpu-group numa0
Use --follow-up B or C to retest one schedule at several head counts.
Use --audit RUN_DIR alone to recompute the results from rank logs and traces on CPU.
"""
import argparse
from contextlib import ExitStack
from decimal import Decimal
import hashlib
import inspect
import json
import os
from pathlib import Path
import signal
from statistics import mean, median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e12_bench as base
import e14_copy_ce
import run
import ulysses_probe
from attention_probe import check, isolated_environment
from report import export, load


VALID = (39777, 39804)
BASELINE = 'A7'
THRESHOLD_MS = 1.5
PINS = {
    'e12_ce.py': e14_copy_ce.BASE_SHA,
    'e12_sp.py': '75d0f1d1b216256b646b1a342def8a4aba53c0b3b90678da1d99debac85144c5',
    'e12_bench.py': '8a082aa0c7d49de92ade13f0f29fabdcb6e2fcc81fd37910b996ce2662a29d84',
    'ulysses_probe.py': '61cd01cbd6ca992e1e6ecf27e7ced03f20e5449fe55ed7408667804602eb94ce',
    'trace_stats.py': 'd415c02807f6a48f71e1c9fb4ad20c05af71fb70d2bbd5d97458659d94e14779',
}
SOURCES = (*PINS, 'e14_copy.py', 'e14_copy_ce.py')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings(follow):
    check(follow in (None, 'B', 'C'), 'unsupported follow-up schedule')
    if follow:
        splits = [BASELINE] + [follow + str(h) for h in (7, 3, 4, 6, 8)]
    else:
        splits = [BASELINE, 'B7', 'C7', 'A6', 'A8']
    return dict(gpu_group='numa0', order=base.DEVICES, groups=base.GROUPS, valid=list(VALID),
                seed=1209, warmup=3, iters=42 if follow else 30, layers=list(base.LAYERS), shape=list(base.SIZE),
                transport='ce', follow_up=follow, splits=splits)


def choices(tags):
    # Unique key per proposal, so one bad head count does not exclude
    # other exact schedules. The native sentinel is fixed by E12.
    return {'native': (14, 14), **{t: (t, int(t[1:])) for t in tags}}


def order(names, step):
    # Balanced Williams rotations. For seven modes also include each reverse
    # row to equalize the number of occurrences of each ordered neighbour pair.
    if len(names) == 7:
        row = [names[(step + i) % 7] for i in (0, 1, 6, 2, 5, 3, 4)]
        return row[::-1] if (step//7) % 2 else row
    if len(names) != 6:
        return base.order(names, step)
    return [names[(step + i) % 6] for i in (0, 1, 5, 2, 4, 3)]


def private_function(fn, old='', new='', *, replace_tail=False, **bindings):
    """Reuse pinned E12 code in an isolated namespace without mutating its globals."""
    filename = Path(inspect.getfile(fn))
    check(sha(filename) == PINS[filename.name], 'unverified benchmark source')
    src = inspect.getsource(fn)
    if old:
        check(src.count(old) == 1, 'unexpected benchmark function')
        src = src.partition(old)[0] + new if replace_tail else src.replace(old, new)
    scope = dict(fn.__globals__, **bindings)
    exec(compile(src, '<E14 '+fn.__name__+'>', 'exec'), scope)
    return scope[fn.__name__]


# The E12 worker handles rank validation, process groups, timing, bitwise
# comparisons against unmodified native Ulysses and post-timing captures.
experiment = private_function(
    base.experiment, "operator = e12_ce if plan['transport']=='ce' else e12_sp",
    "operator = e14_copy_ce", e14_copy_ce=e14_copy_ce, choices=choices, order=order)
worker = private_function(base.worker, experiment=experiment)
launch = private_function(
    ulysses_probe.launch, "module in ('ulysses_probe', 'qk_bench', 'tp_bench', 'e12_bench')",
    "module == 'e14_copy'")
# Reuse the timing/precision validation up to (but excluding) E12's
# serial-vs-overlap summary. E14 compares everything to A7.
validated = private_function(
    base.summarize, "    for valid in plan['valid']:\n        for layer in (*LAYERS, 'all'):",
    "    return trials, checks, profiles\n", replace_tail=True, choices=choices, order=order)


def gaps(events, rank, tag):
    """Measure the actual peer-copy schedule and the exposed inter-SDPA gap."""
    empty = dict(q_to_k_ms=None, sdpa_gap_ms=None, v_tail_ms=None, first_sdpa_ms=None)
    if tag == 'native':
        return empty
    policy, h = tag[0], int(tag[1:])
    copies, sdpa = [], []
    for event in events:
        if event.get('ph') != 'X':
            continue
        name = event['name'].lower()
        if event.get('cat') == 'gpu_memcpy':
            kind = 'P' if 'ptop' in name else 'D' if 'dtod' in name else None
            if not kind:
                continue
            args = event['args']
            if kind == 'D':
                check(args['device'] == rank, 'invalid local copy')
            copies.append((event['ts'], event['ts'] + event['dur'], kind, args['stream'], args['bytes']))
        elif event.get('cat') == 'kernel' and 'cudnn' in name and 'sdpa' in name:
            sdpa.append((event['ts'], event['ts'] + event['dur']))
    copies.sort()
    sdpa.sort()
    middle = {'A': 'PDPDPD', 'B': 'PPPDDD', 'C': 'DDDPPP'}[policy]
    unit = 2 * base.SIZE[1] * base.SIZE[-1]
    check(''.join(t[2] for t in copies) == 'PD'*3 + middle + 'PD'*2
          and [t[4] for t in copies] == [h*unit]*6 + [(14-h)*unit]*6 + [h*unit]*2 + [(14-h)*unit]*2
          and len({t[3] for t in copies}) == 1 and len(sdpa) == 2,
          'wrong copy order, layout or SDPA count')
    for lane in (copies, sdpa):
        check(all(t[1] > t[0] for t in lane) and all(a[1] <= b[0] for a, b in zip(lane, lane[1:])),
              'unexpected GPU intervals')
    check(copies[8 if policy == 'C' else 5][1] <= sdpa[0][0] and copies[11][1] <= sdpa[1][0]
          and sdpa[0][1] <= copies[12][0] and sdpa[1][1] <= copies[14][0], 'broken copy dependency')
    q, k, v = [t for t in copies[6:12] if t[2] == 'P']
    def ms(x):
        return round(float(x)/1000, 6)
    return dict(q_to_k_ms=ms(k[0]-q[1]), sdpa_gap_ms=ms(sdpa[1][0]-sdpa[0][1]),
                v_tail_ms=ms(v[1]-sdpa[0][1]), first_sdpa_ms=ms(sdpa[0][1]-sdpa[0][0]))


def aggregate(trials, profiles):
    out = []
    for valid in VALID:
        modes = list(dict.fromkeys(t['name'] for t in trials if t['valid'] == valid))
        check(BASELINE in modes, 'A7 failed BF16 verification')
        for layer in (*base.LAYERS, 'all'):
            part = [t for t in trials if t['valid'] == valid and (layer == 'all' or t['layer'] == layer)]
            def values(name):
                return [t['slowest_ms'] for t in part if t['name'] == name]
            original = values(BASELINE)
            for name in modes:
                times = values(name)
                pairs = [a-b for a,b in zip(original, times, strict=True)]
                prof = [p for p in profiles if p['valid'] == valid and p['name'] == name]
                out.append(dict(valid=valid, layer=layer, name=name, n=len(times), median_ms=median(times),
                              saved_vs_A7_ms=median(original)-median(times), paired_median_ms=median(pairs),
                              wins=sum(x>0 for x in pairs), peak_mib=max(t['peak_mib'] for t in part if t['name']==name),
                              min_shared_ms=min(p['shared_ms'] for p in prof)))
    for r in out:
        peers = [s for s in out if s['name'] == r['name']]
        r['eligible'] = (r['name'] not in ('native', BASELINE) and len(peers) == 2*(1+len(base.LAYERS))
                         and all(p['min_shared_ms'] > 0 and p['saved_vs_A7_ms'] > 0
                                 and (p['layer'] != 'all' or p['saved_vs_A7_ms'] >= THRESHOLD_MS) for p in peers))
    return out


def analyze(folder):
    plan = load(folder/'plan.json')
    check(all(plan[k] == v for k, v in settings(plan['follow_up']).items())
          and load(folder/'preflight.json')['status'] == 'PASS', 'invalid E14 plan')
    check(plan['hashes'] == {name: sha(folder/'scripts'/name) for name in SOURCES}
          == {name: sha(HERE/name) for name in SOURCES}, 'benchmark source mismatch')
    trials, checks, profiles = validated([load(folder/f'rank{i}.json') for i in range(4)], plan)
    for record in profiles:
        rank, valid, tag = (record[k] for k in ('rank','valid','name'))
        path = folder/'traces'/f'{valid}-{tag}-rank{rank}.json'
        events = json.loads(path.read_bytes(), parse_float=Decimal)['traceEvents']
        check(base.timeline(events, rank, valid, tag, 'ce') == record, 'trace does not match worker')
        record.update(gaps(events, rank, tag))
    return dict(summary=aggregate(trials, profiles), trials=trials, checks=checks, profiles=profiles)


def benchmark(stack, follow):
    locks = base.e11_tune.locked(stack)
    key, _, gpus, topology = base.e11_tune.identity()
    env = isolated_environment(os.environ, base.DEVICES[0])
    env.update(CUDA_VISIBLE_DEVICES='0,3,1,4', OMP_NUM_THREADS='1',
               FLASHINFER_WORKSPACE_BASE=os.environ['FLASHINFER_WORKSPACE_BASE'])
    folder = base.e11_tune.OUTPUT/('e14copy-'+run.stamp())
    folder.mkdir()
    print(folder, flush=True)
    with (folder/'preflight.json').open('w') as log:
        subprocess.run([sys.executable, '-I', '-B', base.ROOT/'workspace/h3/preflight.py', '--gpus', '0,1,3,4'],
                       check=True, env=env, stdout=log, timeout=30)
    (folder/'scripts').mkdir()
    (folder/'traces').mkdir()
    (folder/'gpus.csv').write_text(gpus)
    (folder/'topology.txt').write_text(topology)
    for name in SOURCES:
        (folder/'scripts'/name).write_bytes((HERE/name).read_bytes())
    hashes = {name: sha(folder/'scripts'/name) for name in SOURCES}
    check(all(hashes[k] == v for k,v in PINS.items()), 'unexpected E12 source')
    ids = {int(r.split(',')[0]):r.split(',')[1].strip() for r in gpus.splitlines()}
    run.write(folder/'plan.json', dict(**settings(follow), key=key, hashes=hashes,
              uuids=[ids[i] for i in base.DEVICES], note='Synthetic inputs. Layers are seed labels.'))
    launch(folder, env, locks, 900, module='e14_copy')
    check(base.e11_tune.identity()[0] == key, 'environment changed during benchmark')
    return folder


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--gpu-group', choices=['numa0'])
    mode.add_argument('--audit', type=Path)
    parser.add_argument('--follow-up', choices=['B','C'])
    args = parser.parse_args()
    if args.audit and args.follow_up:
        parser.error('--follow-up requires --gpu-group numa0')
    with ExitStack() as stack:
        folder = args.audit or benchmark(stack, args.follow_up)
        data = analyze(folder)
        if not args.audit:
            for stem, rows in data.items():
                export(folder, stem, rows)
            (base.ROOT/'logs/h3/perf/e14copy-latest').write_text(folder.name)
        for row in data['summary']:
            if row['layer'] == 'all':
                ps = [p for p in data['profiles'] if (p['valid'],p['name']) == (row['valid'],row['name'])]
                gap = mean(p['sdpa_gap_ms'] for p in ps) if row['name'] != 'native' else None
                print(dict(row, sdpa_gap_ms=gap))


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
