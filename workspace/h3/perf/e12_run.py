"""Matched E11, split serial and split overlap FL2VA. Only run after the four-GPU gate."""
import argparse
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import signal
from statistics import mean
import sys

if __name__=='__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import client
import e9_overlay
import e11_cache
import e11_tune
import e12_bench
import provenance
from report import ensure, load
import run

VALID = (39777,39804)
ORDERS = ('forward','reverse')
SHOTS = ('bowl','aerial','keeper')
OFFSETS = (4096,8192)


def select(rows):
    chosen = []
    for h in e12_bench.SPLITS:
        data = [r for r in rows if r['name']==f'overlap_{h}' and r['layer']=='all']
        if (sorted(r['valid'] for r in data)==list(VALID)
                and all(r['candidate'] and r['native_saved_ms']>=3.21 and r['serial_saved_ms']>0
                        and r['trace_min_shared_ms']>0 for r in data)):
            chosen.append((mean(r['median_ms'] for r in data),h))
    ensure(chosen, 'no qualified split at both valid lengths')
    return min(chosen)[1]


def qualify(folder,key):
    plan = load(folder/'plan.json')
    ensure(plan['key']==key and plan['iters']>=30 and plan['warmup']>=3
           and tuple(plan['valid'])==VALID and load(folder/'preflight.json')['status']=='PASS',
           'unqualified benchmark or incompatible environment')
    for name in ('e12_bench.py','e12_sp.py','e12_ce.py','ulysses_probe.py','trace_stats.py'):
        expected = plan['hashes'][name]
        for path in (folder/'scripts'/name,Path(__file__).with_name(name)):
            ensure(hashlib.sha256(path.read_bytes()).hexdigest()==expected,'benchmark source changed')
    data = e12_bench.summarize([load(folder/f'rank{i}.json') for i in range(4)],plan)
    return select(data['summary'])


def plan(first, order):
    ensure(order in ORDERS and first in e12_bench.SPLITS, 'invalid E12 replay')
    modes = ['native',f'serial_{first}',f'overlap_{first}']
    schedule = []
    for i, shot in enumerate(SHOTS):
        rotated = modes[i:]+modes[:i]
        schedule.append((shot,rotated))
    if order=='reverse':
        schedule.reverse()
    specs = []
    for shot, ways in [('warm1',modes),*schedule]:
        for way in (ways[::-1] if order=='reverse' else ways):
            specs.append(dict(name=f'{shot}-{way}',case='standard', mode='tuned', shot=shot,
                              width=1344,height=768,num_frames=120,warmup=shot=='warm1',sp=way))
    return specs


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-group',choices=['numa0'],required=True)
    parser.add_argument('--replay',type=Path,required=True)
    parser.add_argument('--bench',type=Path,required=True)
    parser.add_argument('--order',choices=ORDERS,required=True)
    args=parser.parse_args()
    offset = OFFSETS[ORDERS.index(args.order)]
    inputs = [(s,path,img,prompt,seed+offset) for s,path,img,prompt,seed in client.replay(args.replay)]
    shots = {r[0]:r[1:] for r in inputs}
    with ExitStack() as stack:
        e11_tune.locked(stack)
        key=e11_tune.identity()[0]
        first=qualify(args.bench,key)
        transport=load(args.bench/'plan.json')['transport']
        table=e11_cache.load(e11_tune.CACHE/(key+'.json'),key)
        ensure(table[19904]['chunks']==4 and table[19904]['reuse'],'required E11 policy changed')
        specs=plan(first,args.order)
        root=e11_tune.OUTPUT/('e12-'+run.stamp())
        folder=root/'A-heads'
        folder.mkdir(parents=True)
        orders=run.GROUPS[args.gpu_group]
        provenance.save(root,inputs,orders['B'])
        run.write(root/'plan.json',dict(variants=[folder.name],orders=orders,gpu_group=args.gpu_group,
                  key=key, e9={folder.name:specs}, first=first, order=args.order,
                  bench=args.bench.name, seed_offset=offset, transport=transport))
        run.write(folder/'transport.json',transport)
        run.write(folder/'policy.json',{19904:table[19904]})
        run.write(folder/'schedule.json',[s['mode'] for s in specs])
        run.write(folder/'heads.json',[s['sp'] for s in specs])
        e9_overlay.files(folder)
        (run.ROOT/f'logs/h3/perf/e12-{args.order}-latest').write_text(root.name)
        jobs=[(s['name'], *shots[s['shot']]) for s in specs]
        run.note('verified split',first,14-first,args.order)
        run.run(folder,folder.name,jobs,False,False,group=args.gpu_group,e9=specs)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_: sys.exit(143))
    main()
