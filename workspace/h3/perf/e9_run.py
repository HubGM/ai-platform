"""E9 isolated FL2VA replay. Run with bin/with-h3-research from the project root."""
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
import provenance
import run

VARIANTS = ('A-default', 'A-boundary', 'A-sweep')
SHAPES = {'standard': (1344, 768, 120), 'short': (1344, 768, 96), 'small': (896, 512, 120)}
SHOTS = ('bowl', 'aerial', 'keeper')


def plan(variant):
    rows = []

    def add(mode, shot, case='standard'):
        w, h, frames = SHAPES[case]
        name = shot + ('-' + mode if variant == 'A-sweep' else '')
        if case != 'standard':
            name += '-' + case
        rows.append(dict(name=name, shot=shot, mode=mode, case=case, width=w, height=h,
                         num_frames=frames, warmup=shot.startswith('warm')))

    if variant == 'A-sweep':
        modes = e9_overlay.MODES
        for mode in modes:
            add(mode, 'warm1')
        for shot, order in zip(SHOTS, (modes, modes[::-1], modes[2:]+modes[:2]), strict=True):
            for mode in order:
                add(mode, shot)
    elif variant in ('A-default', 'A-boundary'):
        for shot in ('warm1', 'warm2', *(SHOTS if variant == 'A-default' else SHOTS[::-1])):
            add(variant[2:], shot)
    else:
        raise ValueError('invalid E9 variant')
    if variant != 'A-boundary':
        for case in ('short', 'small'):
            for shot in ('warm1', 'bowl', 'aerial'):
                add('default' if variant == 'A-default' else 'dual4', shot, case)
    return rows


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-group', choices=('numa0',), required=True)
    parser.add_argument('--replay', type=Path, required=True)
    args = parser.parse_args()
    e9_overlay.require_research()
    output = run.ROOT/'outputs/h3/experiments'
    if run.ROOT != Path.cwd() or output.stat().st_dev == Path('/').stat().st_dev:
        raise RuntimeError('check data disk and working directory')
    data = client.replay(args.replay)
    shots = {row[0]: row[1:] for row in data}
    schedules = {v: plan(v) for v in VARIANTS}
    with ExitStack() as stack:
        for name in run.lock_names(args.gpu_group):
            lock = stack.enter_context((run.ROOT/'locks'/(name+'.lock')).open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        session = output/('e9-'+run.stamp())
        session.mkdir()
        orders = run.GROUPS[args.gpu_group]
        provenance.save(session, data, orders['B'])
        run.write(session/'plan.json', dict(variants=VARIANTS, orders=orders, gpu_group=args.gpu_group,
                                            e9=schedules))
        for variant, specs in schedules.items():
            folder = session/variant
            folder.mkdir()
            run.write(folder/'schedule.json', [s['mode'] for s in specs])
            e9_overlay.files(folder)  # Check pins and compile every variant before using a GPU.
        (run.ROOT/'logs/h3/perf/e9-latest').write_text(session.name)
        for variant, specs in schedules.items():
            if (session/'STOP').exists():
                break
            inputs = [(s['name'], *shots[s['shot']]) for s in specs]
            run.run(session/variant, variant, inputs, False, False, group=args.gpu_group, e9=specs)
        run.note('stopped' if (session/'STOP').exists() else 'complete', session)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
