"""Profile one hot E11 request using a private worker overlay and E5 input."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client
import e11_cache
import e11_tune
import provenance
import run
from report import ensure


def capture(replay):
    with ExitStack() as stack:
        e11_tune.locked(stack)
        key = e11_tune.identity()[0]
        policy = e11_cache.load(e11_tune.CACHE/(key+'.json'), key)
        ensure(policy.get(19904, {}).get('chunks') == 4 and policy[19904]['reuse'],
               'need a verified E11 four-chunk write-back entry')
        inputs = [r for r in client.replay(replay) if r[0] in ('warm1', 'bowl')]
        specs = [dict(name=r[0], mode='tuned', width=1344, height=768, num_frames=120,
                      warmup=r[0]=='warm1') for r in inputs]
        session = e11_tune.OUTPUT/('e12trace-'+run.stamp())
        folder = session/'A-buffer'
        folder.mkdir(parents=True)
        orders = run.GROUPS['numa0']
        provenance.save(session, inputs, orders['B'])
        run.write(session/'plan.json', dict(variants=[folder.name], orders=orders, gpu_group='numa0',
                  trace=True, key=key, e9={folder.name: specs}))
        run.write(folder/'schedule.json', ['tuned']*2)
        run.write(folder/'policy.json', {19904: policy[19904]})
        (run.ROOT/'logs/h3/perf/e12trace-latest').write_text(session.name)
        run.run(folder, folder.name, inputs, False, False, trace=True, group='numa0', e9=specs)
        ensure((folder/'capture.json').is_file(), 'incomplete trace')


if __name__ == '__main__':
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-group', choices=['numa0'], required=True)
    parser.add_argument('--replay', type=Path, required=True)
    capture(parser.parse_args().replay)
