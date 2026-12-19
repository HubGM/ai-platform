"""Offline review of all E14.1 AB/BA pairs, including fallback, warmups and slow samples."""
import argparse
from hashlib import sha256
import math
import os
from pathlib import Path
import re
from statistics import mean, median
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import client
import e9_compare as e9
import e10_compare as e10
import e11_compare as e11
import e12_compare
import e13_overlay
import e13_sp
from e14_run import BASE, TEST, GROUP, ORDERS, workload
from report import ensure, load
import run
import telemetry


def metadata(root, replay):
    header = load(root/'plan.json')
    ensure(header['orders'] == ORDERS and header['gpu_group'] == GROUP, 'wrong comparison')
    inputs = client.replay(replay)
    prompts = load(root/'prompts.json')
    sp = e12_compare.sp_policy(load(root/'validation.json'), header['key'])
    ensure(sp == header['sp'], 'SP proof mismatch')
    context, policy = None, None
    plans = {}
    for order, variants in ORDERS.items():
        trial = root/order
        specs, _ = workload(inputs, prompts, order)
        expected = dict(key=header['key'], variants=variants, orders=run.GROUPS[GROUP], specs=specs,
                        gpu_group=GROUP, sp=sp)
        ensure(load(trial/'plan.json') == expected, 'different inputs or plan')
        curr = e11.provenance(trial)
        hashes = load(trial/'versions.json')['scripts_sha256']
        for name in ('e14_run.py','e13_runtime.py','e13_overlay.py','e13_service.py','e13_sp.py',
                     'e12_ce.py','e12_sp.py','e12_compare.py'):
            digest = sha256((trial/'scripts'/name).read_bytes()).hexdigest()
            ensure(digest == hashes[name] == sha256(Path(__file__).with_name(name).read_bytes()).hexdigest(),
                   'study source changed: '+name)
            curr['scripts'][name] = digest
        ensure(context is None or context == curr, 'model, hardware, environment or source changed')
        context = curr
        table = load(trial/TEST/'policy.json')
        ensure((policy is None or policy == table) and load(trial/TEST/'sp.json') == sp,
               'service snapshot changed')
        ensure(table['19904']['chunks'] == 4 and table['19904']['reuse'] is True, 'unqualified TP path')
        policy = table
        plans[order] = specs
    return plans, context, policy, sp


def launch(folder, count):
    cfg = load(folder/'config.json')
    ensure(folder.name in (BASE, TEST) and 'e9' not in cfg and not (folder/'schedule.json').exists()
           and load(folder/'preflight.json')['status'] == 'PASS', 'not a request-driven comparison')
    # Reuse the common launch contract (including absence of replay schedules).
    check_settings(cfg, folder.name)
    ranks = e9.rank_check.check_directory(folder, e9.ORDER)
    ensure(ranks == load(folder/'rank.json'), 'rank mismatch')
    workers = ranks['workers']
    e9.protocol_compare.check_workers(workers, load(folder/'audit.json')['workers'], 'NCCL_PROTO', None, e9.ORDER)
    log = e9.rank_check.ANSI.sub('', (folder/'server.log').read_text(errors='replace'))
    ensure(not any(k in log for k in ('Traceback (most recent call last)', 'ERROR ', 'E78_TP', 'E6_QK',
                                      'E9_TP', 'E11_PICK', 'E12_SP')), 'server error or unexpected patch')
    e9.precision_compare.evidence(log.splitlines(), workers, BASE)
    pids = {w['pid'] for w in workers}
    for pattern in (r'Initializing LoRAManager: .*dtype=torch\.bfloat16,',
                    r'transformer configured for lazy regional torch\.compile with dynamic=True'):
        seen = {int(m[3]) for line in log.splitlines() if re.search(pattern, line)
                and (m := e9.rank_check.WORKER.search(line))}
        ensure(seen == pids, 'missing BF16 or compile evidence')
    init, *blocks = log.split('Video sampling params: steps=')
    ensure(len(blocks) == count and 'E13_' not in init, 'unexpected request count')
    if folder.name == BASE:
        ensure('E13_' not in log and not any((folder/name).exists() for name in
               ('e9-overlay','sp.json','policy.json','middleware')), 'non-stock baseline')
    else:
        e9.e9_overlay.verify(folder)
    return cfg, ranks, blocks


def check_settings(cfg, variant):
    ensure('e9' not in cfg and cfg['ready_s'] > 0 and cfg['ready_epoch'] > cfg['start_epoch'],
           'unexpected schedule or startup time')
    e9.settings(dict(cfg, e9=None), variant, None)


def route(block, pids, table, sp, standard):
    pick = e13_overlay.receipts(block, pids)
    n = pick['tokens_per_rank']
    expected = table.get(str(n), dict(chunks=1, reuse=False))
    ensure(pick['hit'] == (str(n) in table) and pick['chunks'] == expected['chunks']
           and pick['reuse'] == expected['reuse'], 'unexpected TP path')
    decision = e13_sp.receipts(block, pids, pick, sp)
    ensure(not standard or (decision['sp_transport'] == 'ce' and pick['chunks'] == 4),
           'standard request missed a verified path')
    return pick['rid'], dict(**{k:pick[k] for k in ('tokens_per_rank','chunks','reuse','hit','calls')},
                             **decision)


def inspect_launch(folder, specs, table, sp, *, verify_route=route):
    cfg, ranks, blocks = launch(folder, len(specs))
    pids = [w['pid'] for w in ranks['workers']]
    series = telemetry.read(folder/'telemetry.csv', ranks['order'])
    end = cfg['ready_epoch']
    ids, jobs, samples = set(), set(), {}
    for seq, (s, block) in enumerate(zip(specs, blocks, strict=True), 1):
        path = folder/s['name']
        timing, req, frames, stage, pcm = e9.check_request(path, s, seq, block, cfg['cmd'], end)
        end = timing['end_epoch']
        ensure(req['image'] == s['image'] and req['sha256'] == s['image_sha256'] and timing['seed'] == s['seed']
               and sha256(req['fields']['prompt'].encode()).hexdigest() == s['prompt_sha256']
               and timing['job'] not in jobs, 'unexpected input or duplicate job')
        jobs.add(timing['job'])
        decision = {}
        if folder.name == TEST:
            rid, decision = verify_route(block, pids, table, sp, s['case'] == 'standard')
            ensure(rid not in ids, 'duplicate worker request')
            ids.add(rid)
        devices, stats = telemetry.summarize(series, timing)
        ensure(all(g['busy'] and g['peak_mib'] > 0 and math.isfinite(g['mean_w']) and g['mean_w'] > 0
                   for g in devices.values()), 'missing GPU data')
        metrics = dict(api_s=timing['api_s'], stage_s=round(stage,7), encode_s=timing['encode_s'],
                       gpu_seconds=round(timing['api_s']*4,6), **stats)
        mp4 = path/'h3.mp4'
        media = e10.media_check(mp4, s, timing, frames, pcm)
        samples[s['name']] = dict(req=req, metrics=metrics, route=decision, path=mp4, media=media)
    release = load(folder/'released.json')['released_epoch']
    ensure(release > end, 'release before completion')
    return cfg, release, samples


def summarize(pairs):
    out = []
    for order in [*ORDERS, 'both']:
        batch = [p for p in pairs if not p['warmup'] and (p['order'] == order or order == 'both')]
        for group in ('standard','heldout','all','ce','native','tp_only','fallback'):
            hot = [p for p in batch if group in ('all',p['case'],p['sp_transport'])
                   or (p['sp_transport']=='native' and group==('tp_only' if p['chunks']>1 else 'fallback'))]
            if not hot:
                continue
            n = len(hot)
            entry = dict(order=order, group=group, n=n, exact=sum(p['exact'] for p in hot),
                         ce=sum(p['sp_transport']=='ce' for p in hot), tp_split=sum(p['chunks']>1 for p in hot))
            for metric in ('api_s','stage_s','gpu_seconds','gpu_wh'):
                a,b = ([p[metric+'_'+mode] for p in hot] for mode in ('base','test'))
                ensure(all(math.isfinite(x) and x>0 for x in a+b), 'invalid metric')
                entry[metric+'_base'] = round(mean(a),6)
                entry[metric+'_test'] = round(mean(b),6)
                entry[metric+'_saved_pct'] = round(100*(1-sum(b)/sum(a)),5)
                if metric in ('api_s','stage_s'):
                    entry[metric+'_wins'] = sum(x>y for x,y in zip(a,b,strict=True))
                    entry[metric+'_median_delta'] = round(median(x-y for x,y in zip(a,b,strict=True)),6)
                    entry[metric+'_base_total'] = round(sum(a),6)
                    entry[metric+'_test_total'] = round(sum(b),6)
            for mode in ('base','test'):
                for metric in ('peak_mib','max_c'):
                    entry[metric+'_'+mode] = max(p[metric+'_'+mode] for p in hot)
            out.append(entry)
    return out


def analyze(root, replay):
    plans, context, table, sp = metadata(root, replay)
    pairs, starts, cmd, end = [], [], None, 0
    for order, variants in ORDERS.items():
        results = {}
        for variant in variants:
            folder = root/order/variant
            cfg, release, batch = inspect_launch(folder, plans[order], table, sp)
            ensure(end < cfg['start_epoch'] and (cmd is None or cmd == cfg['cmd']), 'overlap or launch mismatch')
            end, cmd = release, cfg['cmd']
            ensure(Path(cmd[cmd.index('--lora-path')+1]).name == context['adapter']['file'], 'adapter changed')
            results[variant] = batch
            starts.append(dict(order=order, variant=variant, ready_s=cfg['ready_s'],
                               first_api_s=batch['warm1']['metrics']['api_s']))
            print('checked',order,variant,len(batch),flush=True)
        for seq,spec in enumerate(plans[order],1):
            name = spec['name']
            a,b = (results[mode][name] for mode in (BASE,TEST))
            ensure(a['req']==b['req'], 'mismatched requests')
            diff = e11.compare_media(a,b)
            exact = all(diff[k] for k in ('video_equal','audio_equal','file_equal')) and (
                    diff['ssim_frames']==124 and diff['ssim_min']==1)
            row = dict(order=order, seq=seq, name=name, case=spec['case'], warmup=spec['warmup'], **b['route'])
            for mode,item in [('base',a),('test',b)]:
                row.update({k+'_'+mode:v for k,v in item['metrics'].items()})
            row.update(api_saved_s=round(row['api_s_base']-row['api_s_test'],6), exact=exact, **diff)
            pairs.append(row)
            print('verified',order,name,exact,flush=True)
    return dict(pairs=pairs, summary=summarize(pairs), starts=starts)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--replay',type=Path,required=True)
    args = parser.parse_args()
    report = analyze(args.root,args.replay)
    for key,rows in report.items():
        (args.root/f'e14-{key}.csv').write_text(e9.table(rows))
    print(e9.table(report['summary']))
    ensure(len(report['pairs']) == 27 and all(p['exact'] for p in report['pairs']), 'incomplete or nonexact output')
