"""Recompute and export E7/E8 measurements from local rank logs and CUDA traces."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import tp_bench as bench
import tp_profile
from report import ensure, load

LAYERS = (0,24,49)


def load_layer(folder, layer):
    plan = load(folder/'plan.json')
    ensure(plan['order']==bench.DEVICES and plan['tp_ranks']==bench.GROUPS and plan['layer']==layer
           and (plan['iters'],plan['warmup'],plan['layer_tokens'],plan['dtype']) == (26,3,19904,'bfloat16'),
           'unexpected TP study plan')
    ensure(load(folder/'preflight.json')['status']=='PASS', 'preflight failed')
    for name in ('tp_bench.py','tp_layer.py','tp_pipeline.py','tp_profile.py'):
        ensure(hashlib.sha256((folder/'scripts'/name).read_bytes()).hexdigest()==plan['sha256'][name],
               'script snapshot mismatch')
    ranks = [load(folder/f'rank{i}.json') for i in range(4)]
    for i,r in enumerate(ranks):
        ensure(r['checks']==load(folder/f'initial{i}.json') and r['trials']==load(folder/f'timed{i}.json'),
               'non-repeatable result')
        m = r['meta']
        ensure((m['layer'],m['tokens'],m['rank'],m['alpha'],m['adapter'])==(layer,19904,128,8,'FrameTurbo4 v1.2')
               and m['synthetic_activations'] and m['synthetic_adaln'],'unexpected input provenance')
        for p in r['profiles']:
            name = p['name']
            mode,n = bench.VARIANTS[name]
            expected = n+1 if mode in ('single','serial_b') else n*2
            ensure(p==tp_profile.analyze(folder/'traces'/f'{name}-rank{i}.json',i,name), 'trace changed')
            ensure(p['nccl_kernels']==p['allreduce_kernels']==expected and p['gemm_kernels']==8*n,
                   'wrong collective or GEMM count')
    tables = bench.summarize(ranks,26)
    ensure(load(folder/'summary.json')==dict(status='measured',variants=tables['summary']), 'summary changed')
    for row in tables['checks']:
        ensure(type(row['bits_differ'])==int and 0<=row['bits_differ']<=19904*5376
               and all(math.isfinite(row[k]) and row[k]>=0 for k in ('rel_l2','max_abs')), 'bad BF16 error')
    return (plan['uuids'],plan['versions'],plan['sha256']), tables


def export(folders,output):
    context = None
    combined = {}
    for folder,layer in zip(folders,LAYERS,strict=True):
        run,tables = load_layer(folder,layer)
        ensure(context is None or context==run,'device or software change')
        context = run
        for name,rows in tables.items():
            combined.setdefault(name,[]).extend(dict(layer=layer,**row) for row in rows)
    output.mkdir(parents=True,exist_ok=True)
    for name,rows in combined.items():
        with (output/('E78-'+name+'.csv')).open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        print(name,len(rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',nargs=3,type=Path,help='measurements for layers 0, 24, 49 in that order')
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    export(args.folders,args.output)
