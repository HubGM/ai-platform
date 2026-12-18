"""Reconstruct the unmodified attention prefix inside the E11 four-chunk trace, CPU only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
from statistics import mean
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import e11_compare
import e9_compare as e9
import ops_profile as ops
from report import ensure, load
import run
import trace_stats

# E11 changes the reductions AFTER the projection, not the Ulysses prefix.
PREFIX = ops.BLOCK[:ops.BLOCK.index(ops.REDUCE)]
ROLES = ('all_to_all_q', 'all_to_all_k', 'all_to_all_v', 'cudnn_sdpa', 'all_to_all_output')


def blocks(kernels, rank):
    result = []
    for i, k in enumerate(kernels):
        if k.op != ops.NORM or k.grid != (19904, 1, 1):
            continue
        selected = {}
        for j, (op, grid, name) in enumerate(PREFIX):
            event = kernels[i+j]
            ensure((event.op, event.grid) == (op, grid),
                   f'unknown kernel {i+j}, expected {op} {grid}, got {event.op} {event.grid}')
            if (name or op) in ROLES:
                selected[name or op] = event
        ensure(tuple(selected) == ROLES, 'missing attention projection or exchange')
        q,k1,v,attention,out = selected.values()
        interval = lambda x: (x.start, x.start+x.us)
        overlap = trace_stats.overlap([interval(x) for x in (q,k1,v,out)], [interval(attention)])
        seq = len(result)
        result.append(dict(rank=rank, step=seq//50, layer=seq%50, input_ms=(q.us+k1.us+v.us)/1000,
                           sdpa_ms=attention.us/1000, output_ms=out.us/1000, shared_ms=overlap['shared_ms']))
    ensure(len(result) == 200, 'incomplete trace')
    return result


def worker(item):
    import ijson
    path, digest, rank = item
    with path.open('rb') as stream:
        ensure(hashlib.file_digest(stream,'sha256').hexdigest() == digest, 'trace was changed')
        stream.seek(0)
        kernels = sorted(ops.read(ijson.items(stream,'traceEvents.item'),rank), key=lambda e:e.start)
    return blocks(kernels, rank)


def elapsed(row, first, penalty):
    """Two ordered groups on a single communication stream, no launch or layout overhead."""
    tx, sdpa, rx = row['input_ms'], row['sdpa_ms'], row['output_ms']
    part = first/14
    ready = tx*part + sdpa*(1+penalty)*part
    compute = max(tx, ready) + sdpa*(1+penalty)*(1-part)
    recv = max(tx, ready) + rx*part
    return max(compute, recv) + rx*(1-part)


def budget(rows):
    out = []
    for first in range(1,14):
        record = dict(first=first, second=14-first)
        for pct in (0,5,10,15,20):
            savings = [elapsed(r,14,0)-elapsed(r,first,pct/100) for r in rows]
            record['ms_saved_slowdown_'+str(pct)] = round(mean(savings),6)
        out.append(record)
    return out


def analyze(root, baseline):
    folder = root/'A-buffer'
    cfg = load(folder/'config.json')
    cap = load(folder/'capture.json')
    ranks = e9.rank_check.check_directory(folder,e9.ORDER)
    ensure(cap['ok'] and cap['shot']=='bowl' and cfg['trace'] and load(folder/'rank.json') == ranks
           and cap['job']==load(folder/'bowl/timing.json')['job']
           and load(folder/'preflight.json')['status']=='PASS', 'incomplete launch')
    e11_compare.provenance(root)
    e9.e9_overlay.verify(folder)
    workers = ranks['workers']
    e9.protocol_compare.check_workers(workers, load(folder/'audit.json')['workers'], 'NCCL_PROTO', None, e9.ORDER)
    pids = [r['pid'] for r in workers]
    logs = (folder/'server.log').read_text(errors='replace').split('Video sampling params: steps=')[1:]
    ensure(len(logs)==2 and [r['rank'] for r in cap['traces']]==list(range(4)), 'missing rank')
    policy = load(folder/'policy.json')
    for i, log in enumerate(logs,1):
        decision = e11_compare.decision(log,pids,i,dict(mode='tuned',case='standard'),policy)
        ensure(decision['chunks']==4 and decision['reuse'], 'unexpected E11 setup')
    for path in (folder,baseline):
        ensure(hashlib.sha256((path/'bowl/h3.mp4').read_bytes()).hexdigest()==load(path/'bowl/timing.json')['sha256'],
               'corrupted MP4')
    a,b = [load(path/'bowl/request.json') for path in (folder, baseline)]
    ensure(a['fields']==b['fields'] and a['sha256']==b['sha256'], 'unmatched E5 request')
    ensure(load(folder/'bowl/timing.json')['sha256']==load(baseline/'bowl/timing.json')['sha256'],
           'E11 trace output differs')
    items = [(folder/r['file'], r['sha256'], r['rank']) for r in cap['traces']]
    with ProcessPoolExecutor(4) as pool:
        rows = [row for group in pool.map(worker, items) for row in group]
    choices = budget(rows)
    for name, records in [('prefix', rows), ('budget', choices)]:
        (root/f'{name}.csv').write_text(e9.table(records))
    print('per rank seconds', {k:sum(r[k] for r in rows)/4000 for k in list(rows[0])[3:]})
    print(e9.table(choices))


if __name__=='__main__':
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('--baseline',type=Path,required=True,help='original E5 A-default folder')
    args=ap.parse_args()
    analyze(args.root,args.baseline)
