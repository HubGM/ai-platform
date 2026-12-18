"""Calibrate only missing H3 lengths offline. Run under bin/with-h3-research."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e9_overlay
import e9_precision
import e11_bench
import e11_cache
import run
from attention_probe import isolated_environment
from report import ensure, load, export
from ulysses_probe import DEVICES, ROOT, launch

FILES = ('e11_bench.py', 'e11_pipeline.py', 'tp_layer.py', 'tp_bench.py', 'tp_diagnose.py',
         'e9_precision.py', 'e9_pipeline.py', 'e11_cache.py')
CACHE = ROOT/'cache/h3-research/h3-tp'
OUTPUT = ROOT/'outputs/h3/experiments'


def identity():
    sources = {k:hashlib.sha256((HERE/k).read_bytes()).hexdigest() for k in FILES}
    e9_overlay.files(Path('A-default'))  # validate current pinned upstream sources
    sources.update(e9_overlay.PINS)
    gpus = run.smi('gpu=index,uuid,pci.bus_id,name,driver_version,power.limit', '0,3,1,4')
    topo = subprocess.check_output(['nvidia-smi','topo','-m'], text=True, timeout=15)
    key = e11_cache.fingerprint(ROOT, sources, gpus, topo)
    return key, sources, gpus, topo


def locked(stack):
    e9_overlay.require_research()
    ensure(ROOT == Path.cwd() and OUTPUT.resolve() == OUTPUT and
           ROOT.stat().st_dev == OUTPUT.stat().st_dev != Path('/').stat().st_dev
           and CACHE.parent.resolve() == CACHE.parent and CACHE.parent.stat().st_dev == ROOT.stat().st_dev
           and not CACHE.is_symlink(), 'check project, output and cache paths')
    locks = []
    for name in run.lock_names('numa0'):
        lock = stack.enter_context((ROOT/'locks'/(name+'.lock')).open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock.fileno())
    return locks


def observed_misses(root):
    # Derive workload sizes from the actual four-rank receipts. Never execute a
    # command or load a Python module from an archived run.
    import e11_compare
    from e9_compare import launch as evidence
    specs, policy = e11_compare.plans(root)
    ensure(e11_compare.provenance(root)['key'] == identity()[0], 'incompatible replay environment')
    requests = specs['A-buffer']
    _, ranks, blocks, _ = evidence(root/'A-buffer', requests)
    pids = [r['pid'] for r in ranks['workers']]
    missing = set()
    for seq, (spec, block) in enumerate(zip(requests, blocks, strict=True), 1):
        pick = e11_compare.decision(block, pids, seq, spec, policy)
        if not pick['hit']:
            missing.add(pick['tokens_per_rank'])
    ensure(missing, 'replay contained no misses')
    return sorted(missing)


def tune(lengths, refresh, locks):
    e9_precision.validate(lengths)
    key, sources, gpus, topo = identity()
    cache = CACHE/(key+'.json')
    table = e11_cache.load(cache, key)
    missing = [n for n in lengths if refresh or n not in table]
    if not missing:
        print('cache hit, no GPU kernels', {n:table[n] for n in lengths})
        return
    folder = OUTPUT/('tune-'+run.stamp())
    folder.mkdir()
    print(folder, flush=True)
    env = isolated_environment(os.environ, DEVICES[0])
    env.update(CUDA_VISIBLE_DEVICES='0,3,1,4', OMP_NUM_THREADS='1',
               FLASHINFER_WORKSPACE_BASE=os.environ['FLASHINFER_WORKSPACE_BASE'])
    with (folder/'preflight.json').open('w') as out:
        subprocess.run([sys.executable,'-I','-B',ROOT/'workspace/h3/preflight.py','--require-model',
                        '--gpus','0,1,3,4'], env=env, stdout=out, timeout=30, check=True)
    (folder/'gpus.csv').write_text(gpus)
    (folder/'topology.txt').write_text(topo)
    ids = {int(r.split(',')[0]):r.split(',')[1].strip() for r in gpus.splitlines()}
    (folder/'scripts').mkdir()
    for name in (*FILES, 'e11_tune.py'):
        (folder/'scripts'/name).write_bytes((HERE/name).read_bytes())
    plan = dict(tune=missing, warmup=3, iters=12, order=DEVICES, uuids=[ids[i] for i in DEVICES],
                sources=sources, key=key)
    run.write(folder/'plan.json', plan)
    launch(folder, env, locks, 750, module='tp_bench')
    ensure(identity()[0] == key, 'benchmark environment changed')
    ranks = [load(folder/f'rank{i}.json') for i in range(4)]
    entries, summary, trials = e11_bench.summarize(ranks, missing, plan['iters'])
    export(folder,'summary',summary)
    export(folder,'trials',trials)
    run.write(folder/'selection.json', entries)
    table.update(entries)
    e11_cache.save(cache, key, table)
    ensure(e11_cache.load(cache,key) == table, 'cache verification failed')
    (ROOT/'logs/h3/perf/tune-latest').write_text(folder.name)
    print('stored',entries)


if __name__ == '__main__':
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-group', choices=('numa0',), required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--tokens', type=int, nargs='+')
    source.add_argument('--from-replay', type=Path, help='calibrate previously unseen lengths offline')
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    with ExitStack() as stack:
        locks = locked(stack)
        lengths = args.tokens if args.tokens else observed_misses(args.from_replay.resolve())
        tune(lengths, args.refresh, locks)
