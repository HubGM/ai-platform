"""Extract built-in H3 stage timings and NCCL setup records from isolated probes."""
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys

from report import ensure, export, load


def collect(folder):
    conf = load(folder/'config.json')
    ranks = load(folder/'rank.json')
    ensure(conf['diagnose'] and '--enable-diffusion-pipeline-profiler' in conf['cmd'], 'expected profile run')
    pids = {w['pid']:w['index'] for w in ranks['workers']}
    events = Counter()
    routes = Counter()
    pattern = re.compile(r'Channel\s+\d+(?:/\d+)?\s*:\s*(\d+)\[(\d+)\]\s*->\s*(\d+)\[(\d+)\]\s+via\s+(\S+)')
    init = re.compile(r'nranks (\d+) cudaDev (\d+) nvmlDev (\d+) busId (\w+)')
    for pid,gpu in pids.items():
        paths = list(folder.glob(f'nccl.*.{pid}.log'))
        ensure(len(paths)==1, f'NCCL log for {pid}')
        log = paths[0].read_text(errors='replace')
        scopes = init.findall(log)
        ensure(scopes and all(int(s[2])==gpu for s in scopes),f'NVML ID mismatch {pid}')
        seen = pattern.findall(log)
        ensure(seen, f'no channels for {pid}')
        for _,a,_,b,route in seen:
            a,b = int(a),int(b)
            ensure(gpu in (a,b) and a in pids.values() and b in pids.values(),(pid,gpu,a,b))
            routes[(a,b,route)] += 1
    rows = [dict(variant=folder.name,src=a,dst=b,transport=route,lines=count)
            for (a,b,route),count in sorted(routes.items())]
    log = (folder/'server.log').read_text(errors='replace')
    blocks = log.split('Video sampling params: steps=4 ')
    ensure(len(blocks)==3 and 'ERROR ' not in log, 'check server.log')
    prof = re.compile(r'DiffusionWorker_SP\d+_TP\d+ pid=(\d+).*?\[DiffusionPipelineProfiler\] (\S+) took ([0-9.]+)s')
    for shot, block in zip(['warm1','bowl'],blocks[1:]):
        t = load(folder/shot/'timing.json')
        ensure(t['job'] in block and f"seed={t['seed']}" in block.splitlines()[0],shot)
        for pid,key,seconds in prof.findall(block):
            events[shot,pids[int(pid)],key.split('.',1)[-1]] += float(seconds)
    stages = [dict(variant=folder.name,shot=shot,gpu=gpu,stage=key,seconds=round(seconds,6))
              for (shot,gpu,key),seconds in sorted(events.items())]
    ensure(stages,'no stage data')
    detail = dict(channels=rows,stages=stages)
    (folder/'diagnostics.json').write_text(json.dumps(detail,indent=2))
    return rows,stages


def main(root):
    all_routes, all_stages = [],[]
    for key in load(root/'plan.json')['variants']:
        channels,stages = collect(root/key)
        print(key,Counter(x['transport'] for x in channels),
              {x['stage']:x['seconds'] for x in stages if x['shot']=='bowl' and x['gpu']==5})
        all_routes.extend(channels)
        all_stages.extend(stages)
    export(root,'channels',all_routes)
    export(root,'stages',all_stages)


if __name__=='__main__':
    os.umask(0o077)
    main(Path(sys.argv[1]))
