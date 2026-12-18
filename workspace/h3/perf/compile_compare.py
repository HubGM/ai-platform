"""Offline E3 analysis. Count observed Dynamo limits and compare matched H3 requests."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import compile_patch
import protocol_compare as single
import protocol_repeat as repeat
import rank_check
from report import SCENES, SHOTS, ensure, load


BASE, TEST = compile_patch.BASE, compile_patch.GUARD
REGIONAL = re.compile(r'Regional compilation applied to (\d+) module\(s\) for repeated blocks')
PREFIX = re.compile(r'(?:\[rank(\d+)\]:)?[WI]\d{4}\s+[\d:.]+\s+(\d+)\s+'
                    r'[^]]*torch/_dynamo/[^]]+\]\s+\[([^]]+)\]\s+(.*)')
LIMIT = re.compile(r'torch\._dynamo hit config\.(\w*limit)\s*\((\d+)\)')
LAYER = re.compile(r"""(?:\bself|L\[['"]self['"]\])\.layer_index\b""")


def compilation(lines, workers):
    """Join interleaved warning lines by process and graph attempt, not proximity."""
    by_pid = {w['pid']:dict(rank=w['rank'], gpu=w['index'], pid=w['pid'],
                            regional_count=0, limits=[]) for w in workers}
    ensure(len(by_pid) == 4, 'expected four distinct worker PIDs')
    pending = {}
    for raw in lines:
        line = rank_check.ANSI.sub('', raw)
        regional = REGIONAL.search(line)
        if regional:
            worker = rank_check.WORKER.search(line)
            ensure(worker and int(worker[3]) in by_pid and int(regional[1]) == 52,
                   'unexpected regional compilation PID or block count')
            by_pid[int(worker[3])]['regional_count'] += 1
        if 'torch._dynamo hit config.' not in line and 'last reason:' not in line:
            continue
        match = PREFIX.search(line)
        ensure(match, 'unattributed Dynamo warning')
        rank,pid,graph,body = match.groups()
        pid = int(pid)
        ensure(pid in by_pid and (rank is None or int(rank) == by_pid[pid]['rank']),
               'Dynamo PID or rank mismatch')
        key = (pid,graph)
        if 'torch._dynamo hit config.' in body:
            hit = LIMIT.search(body)
            ensure(hit, 'unrecognized Dynamo limit')
            event = dict(name=hit[1], threshold=int(hit[2]), graph=graph, reason=None, layer_index=False)
            by_pid[pid]['limits'].append(event)
            pending[key] = event
        elif 'last reason:' in body:
            ensure(key in pending, 'Dynamo reason without matching limit')
            reason = body.split('last reason:',1)[1].split('#',1)[0].strip()
            pending.pop(key).update(reason=reason[:240], layer_index=bool(LAYER.search(reason)))
    ensure(all(w['regional_count'] for w in by_pid.values()), 'missing regional compilation evidence')
    counts = Counter()
    other = []
    for worker in by_pid.values():
        hits = worker['limits']
        worker['recompile_limit_hits'] = sum(e['name'] == 'recompile_limit' for e in hits)
        worker['layer_index_hits'] = sum(e['name'] == 'recompile_limit' and e['layer_index'] for e in hits)
        counts.update(e['name'] for e in hits)
        other.extend(dict(rank=worker['rank'], **e) for e in hits
                     if e['name'] != 'recompile_limit' or not e['layer_index'])
    return dict(workers=list(by_pid.values()), limits_by_name=dict(counts), other_limits=other,
                recompile_limit_hits=counts['recompile_limit'],
                layer_index_hits=sum(w['layer_index_hits'] for w in by_pid.values()),
                missing_reasons=sum(e['reason'] is None for e in other))


def settings(plan, configs):
    ensure(plan['compile_study'] is True and plan['variants'] in ([BASE,TEST],[TEST,BASE]) and
           plan['warmups'] == 2 and plan['measured'] == 3, 'expected two E3 groups with 2+3 shots')
    group = plan['gpu_group']
    order = plan['orders']['A']
    ensure(group in single.GROUPS and order == single.GROUPS[group]['A'], 'unexpected NUMA mapping')
    for name in (BASE, TEST):
        cfg = configs[name]
        ensure(cfg.get('compile_study') is True and cfg['variant'] == name and
               cfg['order'] == order and cfg['policy'] == 'default' and
               cfg['gpu_group'] == group and not cfg.get('nccl_override'), 'configuration mismatch')
        ensure(not any(cfg.get(k) or plan.get(k) for k in ('trace','diagnose','eager','protocol','control')),
               'unexpected extra experiment mode')
    node = group[-1]
    cmd = configs[BASE]['cmd']
    ensure(cmd == configs[TEST]['cmd'] and cmd[:5] ==
           ['numactl','--cpunodebind='+node,'--membind='+node,'vllm','serve'] and '--omni' in cmd and
           not {'--enforce-eager','--profiler-config','--enable-diffusion-pipeline-profiler'}.intersection(
               arg.split('=',1)[0] for arg in cmd), 'launch or profiling mismatch')
    for flag,value in [('--num-gpus','4'),('--tensor-parallel-size','2'),('--usp','2'),('--ring','1'),
                       ('--text-encoder-tp-size','4'),('--vae-patch-parallel-size','4'),
                       ('--task-type','fl2va'),('--lora-backend','peft'),
                       ('--diffusion-attention-backend','CUDNN_ATTN')]:
        ensure(cmd.count(flag) == 1 and cmd[cmd.index(flag)+1] == value, f'unexpected {flag}')
    return order


def analyze(root):
    plan = load(root/'plan.json')
    configs = {name:load(root/name/'config.json') for name in (BASE,TEST)}
    order = settings(plan, configs)
    cards, samples, summaries, stats = [], {}, {}, {}
    last_end = 0
    for name in plan['variants']:
        folder = root/name
        cfg = configs[name]
        ranks = rank_check.check_directory(folder,order)
        ensure(ranks == load(folder/'rank.json'), 'rank verification failed')
        workers = ranks['workers']
        cards.append([(w['index'],w['uuid'],w['pci_bus_id']) for w in workers])
        ensure(cards[0] == cards[-1], 'physical devices changed')
        single.check_workers(workers,load(folder/'audit.json')['workers'],'NCCL_PROTO',None,order)
        source_sha256 = compile_patch.verify(folder)
        with (folder/'server.log').open(errors='replace') as stream:
            stats[name] = compilation(stream,workers)
        stats[name]['source_sha256'] = source_sha256
        batch = samples[name] = single.inspect(folder,ranks['order'])
        ensure(last_end <= cfg['start_epoch'] < cfg['ready_epoch'] <= batch['warm1']['start_epoch'] and
               cfg['ready_s'] > 0, 'group or startup timing mismatch')
        last_end = max(r['end_epoch'] for r in batch.values())
        warm = {s:{k:batch[s][k] for k in ('engine_s','api_s','encode_s')} for s in SHOTS[:2]}
        summaries[name] = dict(**single.summary(batch), ready_s=cfg['ready_s'], warmups=warm,
                               launch_to_first_download_s=round(batch['warm1']['end_epoch']-cfg['start_epoch'],4),
                               recompile_limit_hits=stats[name]['recompile_limit_hits'],
                               layer_index_hits=stats[name]['layer_index_hits'])
    ensure(stats[BASE]['source_sha256'] != stats[TEST]['source_sha256'], 'identical patch receipts')
    ensure(all(samples[BASE][s]['seq'] + samples[TEST][s]['seq'] == 8 for s in SCENES),
           'expected opposite hot-shot order')
    ensure(len({r['job'] for batch in samples.values() for r in batch.values()}) == 2*len(SHOTS),
           'duplicated job IDs')
    pairs = single.pair(root,samples[BASE],samples[TEST])
    saved = {metric:round(100*(1-summaries[TEST]['totals'][metric]/base),3)
             for metric,base in summaries[BASE]['totals'].items()}
    return dict(ok=True, base=BASE, test=TEST, summary=summaries, samples=samples, paired=pairs,
                override={'layer_index':'reference_kv_only'},
                launch_order=plan['variants'], order=order, total_saved_pct=saved, compilation=stats)


def round_data(root, report):
    """Only called with freshly analyzed results. Compare the actual two launches."""
    first = report['launch_order'][0]
    cfg = load(root/first/'config.json')
    versions = load(root/'versions.json')
    ranks = load(root/first/'rank.json')
    context = dict(cmd=cfg['cmd'], model=versions['model_revision'], packages=versions['packages'],
                   adapter=repeat.digest(root/'inputs/FrameTurbo4.verified.json'),
                   sources=[report['compilation'][name]['source_sha256'] for name in (BASE,TEST)],
                   cards=[(w['index'],w['uuid'],w['pci_bus_id']) for w in ranks['workers']])
    end = max(r['end_epoch'] for batch in report['samples'].values() for r in batch.values())
    return dict(report=report, context=context, start=cfg['start_epoch'], end=end)


def startup_rows(reports):
    rows = []
    for number,report in enumerate(reports,1):
        for position,name in enumerate(report['launch_order'],1):
            group = report['summary'][name]
            samples = report['samples'][name]
            row = dict(round=number,position=position,variant=name,ready_s=group['ready_s'],
                       launch_to_first_download_s=group['launch_to_first_download_s'],
                       recompile_limit_hits=group['recompile_limit_hits'],layer_index_hits=group['layer_index_hits'],
                       hot_peak_mib=group['peak_mib'],hot_api_s=group['totals']['api_s'],
                       hot_engine_s=group['totals']['engine_s'])
            for shot in SHOTS[:2]:
                row[shot+'_api_s'] = samples[shot]['api_s']
                row[shot+'_engine_s'] = samples[shot]['engine_s']
                row[shot+'_peak_mib'] = samples[shot]['peak_mib']
                row[shot+'_matches_default'] = samples[shot]['sha256']==report['samples'][BASE][shot]['sha256']
            rows.append(row)
    return rows


def public_csv(report):
    rows = []
    for saved in report['paired']:
        row = repeat.public_row(1,report,saved['shot'],saved)
        del row['round']
        rows.append(row)
    return repeat.public_csv(rows)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--first',type=Path, help='also verify and combine the preceding reverse-order session')
    args = parser.parse_args()
    root = args.root.resolve()
    result = analyze(root)
    payload = json.dumps(result,indent=2,allow_nan=False)
    table = public_csv(result)
    (root/'compile.json').write_text(payload+'\n')
    (root/'compile.csv').write_text(table,newline='')
    if args.first:
        first = args.first.resolve()
        ensure(first!=root, 'two distinct runs required')
        previous = analyze(first)
        combined = repeat.combine(round_data(first,previous),round_data(root,result))
        combined['startup'] = startup_rows((previous,result))
        (root/'repeat.json').write_text(json.dumps(combined,indent=2,allow_nan=False)+'\n')
        for name,rows in [('repeat',combined['paired']),('startup',combined['startup'])]:
            (root/(name+'.csv')).write_text(repeat.public_csv(rows),newline='')
        print('combined hot totals', combined['totals'])
        print('matching MP4s', combined['repeat_file_equal'])
    for name, summary in result['summary'].items():
        print(name,summary)
        print('other limits',len(result['compilation'][name]['other_limits']))
    print('total saved %',result['total_saved_pct'])
