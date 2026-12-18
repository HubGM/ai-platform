"""E14.1. Paired stock vLLM-Omni / E13 launches, with a separate unseen prompt cohort."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path
import signal
import sys
import time

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import client
import e9_overlay
import e11_tune
import e12_compare
import e13_service
import provenance
from report import ensure, load
import run

BASE, TEST = 'A-default', 'A-service'
ORDERS = {'forward': [BASE, TEST], 'reverse': [TEST, BASE]}
SHOTS = ('bowl', 'aerial', 'keeper')
GROUP = 'numa0'


def unseen(directory, rows):
    """Never execute workflow JSON. Only extract the original, independent first-frame prompts."""
    old = {r[3] for r in rows}
    new = set()
    for file in directory.rglob('shots.json'):
        record = load(file)
        if record.get('mode') != '独立首帧':
            continue
        for shot in record['shots']:
            spec = shot['spec']
            if (spec['first'] and not spec['last'] and spec['steps'] == 4
                    and spec['frames'] == 124 and spec['fps'] == 24):
                new.add(spec['prompt'])
    return sorted(new-old, key=lambda s: sha256(s.encode()).digest())


def workload(rows, prompts, order):
    """Balance the six standard requests by seed and reverse them in the second round."""
    inputs = {name:(path,image,prompt,seed) for name,path,image,prompt,seed in rows}
    ensure(set(inputs) == {'warm1','warm2',*SHOTS} and order in ORDERS, 'invalid E1 fixtures')
    ensure(type(prompts) is list and len(prompts) == 13 and all(isinstance(p,str) and p.strip() for p in prompts)
           and len(set(prompts)) == 13 and not set(prompts).intersection(r[3] for r in rows),
           'expected 13 distinct held-out prompts')
    rnd = list(ORDERS).index(order)
    offset = (rnd+1)*65536
    jobs, specs = [], []

    def add(name, shot, case, delta, alternate=None):
        path,image,prompt,seed = inputs[shot]
        seed += offset+delta
        prompt = prompt if alternate is None else alternate
        jobs.append((name,path,image,prompt,seed))
        specs.append(dict(name=name, shot=shot, case=case, seed=seed, warmup=name.startswith('warm'),
                          width=1344, height=768, num_frames=120, image=path,
                          image_sha256=sha256(image).hexdigest(), prompt_sha256=sha256(prompt.encode()).hexdigest()))

    add('warm1','warm1','standard',32768)
    primary = [(shot,j) for j in range(2) for shot in SHOTS]
    for shot,j in (primary[::-1] if rnd else primary):
        add(f'{shot}-{j+1}',shot,'standard',j*4096)
    # Each held-out text runs once per backend. Freeze the image for the same input geometry.
    for i in range(rnd, len(prompts), 2):
        add(f'novel-{i+1:02}', 'aerial','heldout',8192+i,prompts[i])
    return specs,jobs


def exercise(jobs):
    def replay(folder, session, base, meta, server):
        client.measure(folder, session, base, meta, jobs)
    return replay


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-group', choices=(GROUP,), required=True)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--sp-validation', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--stories', type=Path)
    source.add_argument('--prompts', type=Path, help='private frozen prompts.json from a prior run')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    rows = client.replay(args.replay)
    prompts = unseen(args.stories, rows) if args.stories else load(args.prompts)
    plans = {order:workload(rows,prompts,order) for order in ORDERS}
    run.note('planned pairs including warmups', {k:len(v[0]) for k,v in plans.items()})
    if args.dry_run:
        return
    os.environ.pop('PYTHONPATH', None)
    os.environ['PYTHONNOUSERSITE'] = '1'
    with ExitStack() as stack:
        e11_tune.locked(stack)
        key = e11_tune.identity()[0]
        table = e13_service.snapshot(key, False)
        ensure(table.get(19904,{}).get('chunks') == 4 and table[19904]['reuse'], 'missing TP strategy')
        proof = args.sp_validation.resolve()
        ensure(proof.parent == e11_tune.OUTPUT and proof.name.startswith('e12-'), 'expected local E12 record')
        validation = load(proof/'e12-verified.json')
        sp = e12_compare.sp_policy(validation, key)
        root = e11_tune.OUTPUT/('e14-'+run.stamp())
        root.mkdir(mode=0o700)
        run.write(root/'prompts.json', prompts)
        run.write(root/'validation.json', validation)
        run.write(root/'plan.json', dict(key=key, orders=ORDERS, gpu_group=GROUP, sp=sp))
        (run.ROOT/'logs/h3/perf/e14-latest').write_text(root.name)
        for order,variants in ORDERS.items():
            trial = root/order
            trial.mkdir()
            specs,jobs = plans[order]
            provenance.save(trial, rows, run.GROUPS[GROUP]['B'])
            run.write(trial/'plan.json',dict(key=key,variants=variants,orders=run.GROUPS[GROUP],
                                           specs=specs,gpu_group=GROUP,sp=sp))
            for variant in variants:
                folder = trial/variant
                folder.mkdir()
                if variant == TEST:
                    run.write(folder/'policy.json', table)
                    run.write(folder/'sp.json', sp)
                    e9_overlay.files(folder)
        for order,variants in ORDERS.items():
            trial = root/order
            jobs = plans[order][1]
            for variant in variants:
                if (root/'STOP').exists() or (trial/'STOP').exists():
                    return
                ensure(e11_tune.identity()[0] == key, 'hardware, library or model changed')
                folder = trial/variant
                if variant == BASE:
                    # No service callback, overlay, schedule or private worker loader.
                    run.run(folder,BASE,jobs,False,False,group=GROUP)
                else:
                    run.run(folder,TEST,[],False,False,group=GROUP,service=exercise(jobs))
                if (trial/'STOP').exists():
                    return
                ensure(all((folder/s[0]/'timing.json').is_file() for s in jobs), 'incomplete replay')
                run.write(folder/'released.json',dict(released_epoch=time.time()))
        run.note('complete', root)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_: sys.exit(143))
    main()
