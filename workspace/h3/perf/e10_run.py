"""Research-only mixed-length replay with rank consensus. Requires verified E9 outputs."""
import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client
import e9_overlay
import e9_run
import e10_policy
import provenance
import run
from report import ensure, load

VARIANT = 'A-adaptive'


def select(base, diagnostic):
    rows = load(base/'e9.json')['samples']
    lengths = sorted({r['tokens_per_rank'] for r in rows if r['mode'] == 'dual4'})
    ensure(lengths == [8992, 17344, 17376, 19904], 'unexpected E9 lengths')
    source = load(diagnostic/'plan.json')
    ensure(sorted(source['e9_tokens']) == lengths and source['order'] == [0, 3, 1, 4]
           and load(diagnostic/'summary.json') == dict(status='checked', rows=48), 'wrong layer checks')
    ids = [w['uuid'] for w in load(base/'A-sweep/rank.json')['workers']]
    ensure(ids == source['uuids'], 'physical devices changed')
    evidence = [r for i in range(4) for r in load(diagnostic/f'rank{i}.json')]
    table = e10_policy.candidates(evidence, lengths)
    for n, chunks in table.items():
        if chunks == 4:
            items = [r for r in rows if r['mode'] == 'dual4' and r['tokens_per_rank'] == n]
            ensure(len([r for r in items if not r['warmup']]) >= 2 and all(
                r['video_equal'] and r['audio_equal'] and r['file_equal'] for r in items), 'failed E9 media')
    return table


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-group', choices=['numa0'], required=True)
    parser.add_argument('--e9', type=Path, required=True)
    parser.add_argument('--diagnostic', type=Path, required=True)
    args = parser.parse_args()
    e9_overlay.require_research()
    output = run.ROOT/'outputs/h3/experiments'
    if run.ROOT != Path.cwd() or output.stat().st_dev == Path('/').stat().st_dev:
        raise RuntimeError('check data disk and working directory')
    base = args.e9.resolve()
    table = select(base, args.diagnostic)
    data = client.replay(base)
    shots = {r[0]: r[1:] for r in data}
    specs = [dict(s, mode='auto') for s in e9_run.plan('A-default')]
    orders = run.GROUPS[args.gpu_group]
    with ExitStack() as stack:
        for name in run.lock_names(args.gpu_group):
            lock = stack.enter_context((run.ROOT/'locks'/(name+'.lock')).open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        session = output/('e10-'+run.stamp())
        session.mkdir()
        provenance.save(session, data, orders['B'])
        folder = session/VARIANT
        folder.mkdir()
        run.write(folder/'policy.json', table)
        run.write(folder/'schedule.json', [s['mode'] for s in specs])
        run.write(session/'plan.json', dict(variants=[VARIANT], orders=orders, e9={VARIANT:specs},
                                            gpu_group=args.gpu_group, base=base.name,
                                            diagnostic=args.diagnostic.name))
        e9_overlay.files(folder)
        (run.ROOT/'logs/h3/perf/e10-latest').write_text(session.name)
        inputs = [(s['name'], *shots[s['shot']]) for s in specs]
        run.run(folder, VARIANT, inputs, False, False, group=args.gpu_group, e9=specs)
        run.note('stopped' if (session/'STOP').exists() else 'complete', session)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
