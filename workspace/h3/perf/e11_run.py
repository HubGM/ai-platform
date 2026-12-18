"""E11 whole-video replay with fresh seeds, paired control and a deliberate unseen length."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client
import e9_overlay
import e11_cache
import e11_tune
import provenance
import run
from report import ensure

VARIANTS = ('A-default', 'A-buffer')
CASES = {
    'standard': (1344, 768, 120, ('warm1','bowl','aerial','keeper')),
    'medium': (1120, 640, 96, ('warm1','bowl','aerial')),
    'miss': (896, 512, 96, ('warm1','bowl')),
}
SEED_OFFSET = 4096


def plan(variant):
    ensure(variant in VARIANTS, 'unknown E11 variant')
    specs = []
    for case, (w, h, f, shots) in CASES.items():
        for i, shot in enumerate(shots):
            modes = ('default',)
            if variant == 'A-buffer':
                modes = ('tuned',) if case == 'miss' else ('tuned','toggle')[::1 if i%2 else -1]
            for mode in modes:
                specs.append(dict(name=f'{shot}-{case}-{mode}', mode=mode, shot=shot, case=case, width=w,
                                  height=h, num_frames=f, warmup=shot.startswith('warm')))
    return specs


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-group', choices=['numa0'], required=True)
    parser.add_argument('--replay', type=Path, required=True)
    args = parser.parse_args()
    data = [(shot, path, image, prompt, seed+SEED_OFFSET)
            for shot, path, image, prompt, seed in client.replay(args.replay)]
    shots = {r[0]: r[1:] for r in data}
    schedules = {variant: plan(variant) for variant in VARIANTS}
    with ExitStack() as stack:
        e11_tune.locked(stack)
        key = e11_tune.identity()[0]
        table = e11_cache.load(e11_tune.CACHE/(key+'.json'), key)
        ensure(all(n in table and table[n]['chunks'] > 1 for n in (12128,19904)),
               'missing split candidates for paired E11 replay, run e11_tune.py first')
        # Limit this benchmark snapshot to calibrated controls and hold out the last shape.
        snapshot = {n: table[n] for n in (12128, 19904)}
        session = e11_tune.OUTPUT/('e11-'+run.stamp())
        session.mkdir()
        orders = run.GROUPS[args.gpu_group]
        provenance.save(session, data, orders['B'])
        run.write(session/'plan.json', dict(variants=VARIANTS, orders=orders, gpu_group=args.gpu_group,
                                            e9=schedules, key=key, seed_offset=SEED_OFFSET))
        for variant, specs in schedules.items():
            folder = session/variant
            folder.mkdir()
            run.write(folder/'schedule.json', [s['mode'] for s in specs])
            if variant == 'A-buffer':
                run.write(folder/'policy.json', snapshot)
            e9_overlay.files(folder)
        (run.ROOT/'logs/h3/perf/e11-latest').write_text(session.name)
        for variant, specs in schedules.items():
            if (session/'STOP').exists():
                break
            ensure(e11_tune.identity()[0] == key, 'device or software changed during the study')
            inputs = [(s['name'], *shots[s['shot']]) for s in specs]
            run.run(session/variant, variant, inputs, False, False, group=args.gpu_group, e9=specs)
        run.note('stopped' if (session/'STOP').exists() else 'complete', session)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
