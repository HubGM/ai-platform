"""Offline E13 mixed FL2VA service audit. No CUDA, network or live cache reads."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, quantiles
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import e9_compare as e9
import e10_compare as e10
import e11_compare as e11
import e13_overlay
import e13_service
from report import ensure, load
import telemetry

SERVICE = 'A-service'
TOKENS = {'standard': 19904, 'medium': 12128, 'small': 8992, 'miss': 7840}


def plan(root):
    saved = load(root/'plan.json')
    specs = saved['specs']
    ensure(saved['variants'] == [SERVICE] and saved['gpu_group'] == 'numa0'
           and saved['orders'] == {'A': e9.ORDER, 'B': '0,1,3,4'} and saved['holdout'] == TOKENS['miss']
           and specs == e13_service.plan(len(specs)//len(TOKENS)-1), 'invalid mixed workload')
    context = e11.provenance(root)
    ensure(context['key'] == saved['key'], 'cache identity mismatch')
    hashes = load(root/'versions.json')['scripts_sha256']
    for name in ('e13_runtime.py', 'e13_service.py', 'e13_overlay.py'):
        digest = hashlib.sha256((root/'scripts'/name).read_bytes()).hexdigest()
        ensure(digest == hashes[name], 'service source mismatch')
        context['scripts'][name] = digest
    policy = load(root/SERVICE/'policy.json')
    for case, n in TOKENS.items():
        ensure((str(n) in policy) == (case != 'miss'), 'wrong held-out length')
    return specs, context, policy


def launch(folder, count):
    """Request lengths and order come from actual worker votes, with no worker schedule."""
    cfg = load(folder/'config.json')
    ensure(cfg['variant'] == SERVICE and cfg['order'] == e9.ORDER and cfg['policy'] == 'default'
           and cfg['gpu_group'] == 'numa0' and cfg['start_epoch'] < cfg['ready_epoch'] and cfg['ready_s'] > 0
           and not any(cfg.get(k) for k in ('trace','eager','diagnose','e9','nccl_override'))
           and not (folder/'schedule.json').exists() and load(folder/'preflight.json')['status'] == 'PASS',
           'invalid service configuration')
    ranks = e9.rank_check.check_directory(folder, e9.ORDER)
    ensure(ranks == load(folder/'rank.json'), 'GPU mapping changed')
    workers = ranks['workers']
    e9.protocol_compare.check_workers(workers, load(folder/'audit.json')['workers'], 'NCCL_PROTO', None, e9.ORDER)
    source = e9.e9_overlay.verify(folder)
    log = e9.rank_check.ANSI.sub('', (folder/'server.log').read_text(errors='replace'))
    e9.precision_compare.evidence(log.splitlines(), workers, 'A-default')
    init, *blocks = log.split('Video sampling params: steps=')
    ensure(len(blocks) == count+1 and 'E13_' not in init and 'E9_TP' not in log
           and 'E11_PICK' not in log and log.count('E13_PICK') == log.count('E13_END') == 4*(count+1),
           'unexpected request or receipt count')
    cancel = blocks.pop(1)
    ensure(not any('Traceback (most recent call last)' in b or 'ERROR ' in b for b in [init, *blocks]),
           'unexpected service error outside cancellation')
    return cfg, ranks, blocks, cancel, source


def references(e9_root, e11_root, specs, context, cmd):
    """Decode once per distinct archived input. Only the small case uses the original E9 seeds."""
    required = {(s['case'], s['shot']) for s in specs}
    refs = {}
    for root, small in ((e9_root, True), (e11_root, False)):
        source = e10.provenance(root)
        ensure(all(context[k] == source[k] for k in ('model', 'adapter', 'hardware', 'packages')),
               'baseline dependencies changed')
        folder = root/e11.BASE
        schedule = e9.plan(e11.BASE) if small else e11.e11_run.plan(e11.BASE)
        cfg, ranks, blocks, _ = e9.launch(folder, schedule)
        ensure(cfg['cmd'] == cmd, 'unexpected service or baseline command')
        for seq, (spec, block) in enumerate(zip(schedule, blocks, strict=True), 1):
            key = spec['case'], spec['shot']
            if key not in required or (spec['case'] == 'small') != small:
                continue
            path = folder/spec['name']
            timing, req, frames, _, pcm = e9.check_request(path, spec, seq, block, cmd, cfg['ready_epoch'])
            e9.receipts(block, [w['pid'] for w in ranks['workers']], 'default', seq)
            mp4 = path/'h3.mp4'
            ensure(key not in refs, 'duplicate baseline')
            refs[key] = dict(path=mp4, req=req, media=e10.media_check(mp4, spec, timing, frames, pcm))
    ensure(required == refs.keys(), 'missing matched original')
    return refs


def check_policy(receipt, policy, case):
    n = TOKENS[case]
    expected = policy.get(str(n), {'chunks':1, 'reuse':False})
    ensure(receipt['tokens_per_rank'] == n and receipt['hit'] == (str(n) in policy)
           and receipt['chunks'] == expected['chunks'] and receipt['reuse'] == expected['reuse'],
           'request did not use its frozen policy')


def cancellation(block, record, pids, policy, seed):
    """Distinguish an actual cooperative abort from an API deletion followed by a full drain."""
    job = record['job']
    ensure(re.fullmatch('[A-Za-z0-9_-]+', job) and record['status'] == 404
           and 0 < record['elapsed_s'] < 180 and block.startswith('4 ')
           and re.search(rf'\bseed={seed+8192}\b', block.splitlines()[0])
           and f'DELETE /v1/videos/{job} ' in block and f'GET /v1/videos/{job} ' in block,
           'missing cancellation evidence')
    if 'status=cancel' in block:
        receipt = e13_overlay.cancelled_receipts(block, pids)
        result = 'aborted'
    else:
        receipt = e13_overlay.receipts(block, pids)
        result = 'full_drain'
    check_policy(receipt, policy, 'standard')
    return receipt, dict(outcome=result, calls=receipt['calls'], delete_to_check_s=round(record['elapsed_s'], 5),
                         http_after_delete=record['status'])


def summary(rows):
    """Inclusive linearly interpolated quantiles. Use wall elapsed time, including client gaps."""
    elapsed = []
    for case in ('all', *TOKENS):
        subset = [r for r in rows if case == 'all' or r['case'] == case]
        hot = [r for r in subset if not r['warmup']]
        ensure(hot, 'missing measured '+case)
        out = dict(case=case, n=len(hot), checked=len(subset),
                   exact=sum(all(r[k] for k in ('file_equal','video_equal','audio_equal')) for r in subset),
                   hits=sum(r['hit'] for r in hot), split=sum(r['chunks'] > 1 for r in hot))
        for metric in ('api_s','stage_s'):
            values = [r[metric] for r in hot]
            q = quantiles(values, n=100, method='inclusive') if len(values)>1 else values*99
            out[metric+'_mean'] = round(mean(values), 6)
            out[metric+'_p50'] = round(q[49], 6)
            out[metric+'_p95'] = round(q[94], 6)
        for metric in ('api_s','peak_mib'):
            out[metric+'_first'], out[metric+'_last'] = hot[0][metric], hot[-1][metric]
            out[metric+'_change'] = round(hot[-1][metric]-hot[0][metric], 6)
        out.update(peak_mib=max(r['peak_mib'] for r in hot), max_c=max(r['max_c'] for r in hot),
                   span_s=None, clips_per_hour=None)
        if case == 'all':
            # Per-case spans would count time spent serving unrelated clips.
            span = hot[-1]['end_s'] - hot[0]['start_s']
            ensure(span > 0 and all(a['end_s'] <= b['start_s'] for a,b in zip(hot, hot[1:])),
                   'bad request timing')
            out.update(span_s=round(span,6), clips_per_hour=round(3600*len(hot)/span,4))
        elapsed.append(out)
    return elapsed


def analyze(root, e9_root, e11_root):
    specs, context, policy = plan(root)
    folder = root/SERVICE
    cfg, ranks, blocks, abort, source = launch(folder, len(specs))
    cmd = cfg['cmd']
    ensure(Path(cmd[cmd.index('--lora-path')+1]).name == context['adapter']['file'], 'adapter mismatch')
    refs = references(e9_root, e11_root, specs, context, cmd)
    pids = [w['pid'] for w in ranks['workers']]
    cancellation_job = load(folder/'cancel.json')
    first_seed = int(refs['standard','warm1']['req']['fields']['seed'])
    cancelled, probe = cancellation(abort, cancellation_job, pids, policy, first_seed)
    sp = load(folder/'sp.json') if (folder/'sp.json').exists() else None
    ensure(load(root/'plan.json').get('sp')==sp,'SP policy changed')
    if sp:
        import e13_sp
        probe.update(e13_sp.receipts(abort,pids,cancelled,sp))
    jobs, rids = {cancellation_job['job']}, {cancelled['rid']}
    series = telemetry.read(folder/'telemetry.csv', ranks['order'])
    rows, details, end = [], {}, cfg['ready_epoch']
    for i, (spec, block) in enumerate(zip(specs, blocks, strict=True), 1):
        path = folder/spec['name']
        # mixed_client calls client.measure separately for each request.
        timing, req, frames, stage, pcm = e9.check_request(path, spec, 1, block, cmd, end)
        end = timing['end_epoch']
        pick = e13_overlay.receipts(block, pids)
        ensure(pick == load(path/'receipt.json') and pick['rid'] not in rids and timing['job'] not in jobs,
               'duplicate or stale request receipt')
        jobs.add(timing['job'])
        rids.add(pick['rid'])
        check_policy(pick, policy, spec['case'])
        base = refs[spec['case'], spec['shot']]
        ensure(req == base['req'], 'unmatched image, prompt, seed or API parameters')
        stats, metrics = telemetry.summarize(series, timing)
        ensure(all(s['busy'] > 0 and s['peak_mib'] > 0 and math.isfinite(s['mean_w'])
                   and s['mean_w'] > 0 for s in stats.values()), 'incomplete GPU data')
        mp4 = path/'h3.mp4'
        media = e10.media_check(mp4, spec, timing, frames, pcm)
        diff = e11.compare_media(base, dict(path=mp4, media=media))
        keep = {k:pick[k] for k in ('tokens_per_rank','chunks','reuse','hit','calls')}
        if sp:
            keep.update(e13_sp.receipts(block,pids,pick,sp))
            ensure((keep['sp_transport']=='ce')==(spec['case']=='standard'),'unexpected SP route')
        rows.append(dict(seq=i, cycle=spec['cycle'], case=spec['case'], shot=spec['shot'],
                         warmup=spec['warmup'], width=spec['width'], height=spec['height'], frames=frames,
                         audio_samples=pcm, **keep, start_s=round(timing['start_epoch']-cfg['ready_epoch'],6),
                         end_s=round(end-cfg['ready_epoch'],6), api_s=timing['api_s'], stage_s=round(stage,7),
                         encode_s=timing['encode_s'], **metrics, **diff))
        details[spec['name']] = dict(devices=stats, media=media, receipt=pick)
        print('verified', spec['name'], diff['file_equal'], flush=True)
    ensure(len(rows) >= 2 and rows[1]['case'] == 'medium' and rows[1]['file_equal'],
           'first post-cancellation request failed')
    probe.update(recovered=True, recovery_case=rows[1]['case'], recovery_api_s=rows[1]['api_s'])
    return dict(samples=rows, summary=summary(rows), cancellation=[probe], policy=policy,
                source_sha256=source, provenance=context, requests=details)


def write(root, report):
    (root/'e13.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for key in ('samples','summary','cancellation'):
        (root/f'e13-{key}.csv').write_text(e9.table(report[key]))
    print(e9.table(report['summary']), e9.table(report['cancellation']))
    ensure(all(r['file_equal'] and r['video_equal'] and r['audio_equal']
               and r['ssim_frames'] == r['frames'] and r['ssim_min'] == 1 for r in report['samples']),
           'non-identical service output, inspect e13-samples.csv')


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--e9', type=Path, required=True)
    parser.add_argument('--e11', type=Path, required=True)
    args = parser.parse_args()
    write(args.root, analyze(args.root, args.e9, args.e11))
