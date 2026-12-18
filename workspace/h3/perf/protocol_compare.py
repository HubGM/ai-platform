"""Offline paired H3 E2 analysis. Run with the session root after both launches.

protocol.csv has one row per hot shot. Positive savings mean lower values.
mean_w sums per-device power averages over a request. protocol.json
also contains warmup checks, per-device metrics and media comparisons.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import audit
import quality
import rank_check
import telemetry
from report import SHOTS, SCENES, ensure, export, load
from run import GROUPS


BASE = 'A-default'
METRICS = ('api_s', 'engine_s', 'encode_s', 'peak_mib', 'mean_w', 'gpu_wh')


def settings(plan, configs):
    variants = plan['variants']
    ensure(len(variants) == 2 and len(set(variants)) == 2 and BASE in variants and
           all(re.fullmatch(r'A-[a-zA-Z0-9_-]+', k) for k in variants), 'expected A-default and one A variant')
    ensure(plan['warmups'] == 2 and plan['measured'] == 3, 'expected two warmups and three measurements')
    test = next(k for k in variants if k != BASE)
    group = plan['gpu_group']
    ensure(group in GROUPS and plan['orders']['A'] == GROUPS[group]['A'], 'unexpected NUMA mapping')
    ensure('A-'+plan['protocol'] == test and set(configs) == set(variants), 'variant or plan mismatch')
    ref, cand = configs[BASE], configs[test]
    override = cand['nccl_override']
    ensure(ref['nccl_override'] == {} and isinstance(override, dict) and len(override) == 1,
           'expected one candidate NCCL override')
    key, value = next(iter(override.items()))
    ensure(re.fullmatch(r'NCCL_[A-Z0-9_]+', key) and isinstance(value, str) and value.strip(),
           'invalid NCCL override')
    for name, cfg in configs.items():
        ensure(cfg['variant'] == name and cfg['order'] == plan['orders']['A'] and cfg['policy'] == 'default' and
               cfg['gpu_group'] == group, f'{name} configuration')
        audit.expected_nccl(cfg)
        ensure(not any(cfg.get(k) for k in ('trace', 'diagnose', 'eager')), 'not a clean timing run')
    cmd = ref['cmd']
    node = group[-1]
    ensure(cmd == cand['cmd'] and cmd[:3] == ['numactl', '--cpunodebind='+node, '--membind='+node] and
           not {'--enforce-eager', '--profiler-config', '--enable-diffusion-pipeline-profiler'}.intersection(cmd),
           'launch mismatch or profiler enabled')
    return test, key, value


def check_workers(workers, observed, key, expected, order):
    ensure(len(observed) == len(order.split(',')) in (2, 4) and [(w['pid'], w['index']) for w in workers] ==
           [(w['pid'], w['gpu']) for w in observed], 'worker identity mismatch')
    for worker in observed:
        env = worker['env']
        ensure(set(audit.ALLOW) <= env.keys(), 'incomplete worker audit')
        ensure(env['CUDA_VISIBLE_DEVICES'] == order and env['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID',
               'CUDA device mismatch')
        ensure(key in env and env[key] == expected and
               all(v is None for k,v in env.items() if k.startswith('NCCL_') and k != key),
               'unexpected or missing audited NCCL setting')


def sequence(folder):
    records = [load(folder/shot/'timing.json') for shot in SHOTS]
    ensure([r['shot'] for r in records] == list(SHOTS), 'incorrect shot labels')
    records.sort(key=lambda r:r['seq'])
    ensure([r['shot'] for r in records[:2]] == list(SHOTS[:2]), 'warmup order')
    end = 0
    for i,r in enumerate(records, 1):
        ensure(r['variant'] == folder.name and r['seq'] == i and r['warmup'] is (i <= 2),
               f"sequence mismatch for {r['shot']}")
        ensure(end <= r['start_epoch'] < r['end_epoch'] and
               abs(r['api_s'] - (r['end_epoch']-r['start_epoch'])) < .01, 'invalid timing window')
        end = r['end_epoch']
    return records


def inspect(folder, order):
    """Use actual server sequence to check the log, retaining shot keys for pairing."""
    ensure(load(folder/'preflight.json')['status'] == 'PASS', f'{folder.name} preflight')
    log = (folder/'server.log').read_text(errors='replace')
    ensure('ERROR ' not in log and 'Traceback (most recent call last)' not in log and
           log.count('4 denoiser forwards') >= len(order), f'{folder.name} server or adapter failure')
    blocks = log.split('Video sampling params: steps=')[1:]
    ensure(len(blocks) == len(SHOTS), 'unexpected number of server requests')
    series = telemetry.read(folder/'telemetry.csv', order)
    result = {}
    for t, block in zip(sequence(folder), blocks):
        shot = t['shot']
        path = folder/shot
        req, job = load(path/'request.json'), load(path/'job.json')
        fields = req['fields']
        image = folder.parent/'inputs'/Path(req['image']).name
        ensure(hashlib.sha256(image.read_bytes()).hexdigest() == req['sha256'], f'{shot} input changed')
        ensure(str(t['seed']) == fields['seed'] and block.startswith('4 ') and
               re.search(rf"\bseed={int(t['seed'])}\b", block.splitlines()[0]), f'{shot} seed or steps')
        ensure(t['job'] == job['id'] and job['status'] == 'completed' and
               job['num_frames'] == 124 and job['fps'] == 24 and
               all(job[k] == fields[k] for k in ('prompt','model')), f'{shot} job mismatch')
        ensure('4/4 [' in block and f"[OmniTiming] req={t['job']}" in block and
               'frames=124 frame_shape=(768, 1344, 3)' in block and 'audio_present=True' in block,
               f'{shot} missing log evidence')
        ensure(abs(t['engine_s'] - job['stage_durations']['stage_0_gen_ms']/1000) < .1 and
               t['api_s'] >= job['inference_time_s'] >= t['engine_s'] > 0 and t['encode_s'] > 0,
               f'{shot} inconsistent times')
        cards, metrics = telemetry.summarize(series, t)
        ensure(all(r['busy'] and r['peak_mib'] > 0 and math.isfinite(r['mean_w']) and
                   r['mean_w'] > 0 for r in cards.values()), f'{shot} incomplete activity')
        clip = quality.inspect(folder.parent, folder.name, shot)
        ensure(clip['ok'] and clip['sha256'] == t['sha256'], f"{shot} media: {clip['issues']}")
        result[shot] = dict(**t, **metrics, devices=cards, media=clip,
                            mean_w=round(sum(c['mean_w'] for c in cards.values()), 2))
    return result


def summary(samples):
    hot = [samples[s] for s in SCENES]
    totals = {k:round(sum(r[k] for r in hot), 4) for k in ('engine_s','api_s','gpu_wh')}
    return dict(medians={k:median(r[k] for r in hot) for k in METRICS}, totals=totals,
                peak_mib=max(r['peak_mib'] for r in hot), max_c=max(r['max_c'] for r in hot),
                busy_samples=sum(r['busy_samples'] for r in hot),
                gen5x16_busy=sum(r['gen5x16_busy'] for r in hot))


def pair(root, default, candidate):
    rows = []
    for shot in SHOTS:
        a,b = default[shot], candidate[shot]
        ensure(a['media']['request_sha256'] == b['media']['request_sha256'], f'{shot} different request')
        if shot not in SCENES:
            continue
        quality.compare(root, b['media'], a['media'])
        ensure(b['media']['ok'], f"{shot} comparison: {b['media']['issues']}")
        diff = b['media']['vs_default']
        row = dict(shot=shot, base=a['variant'], test=b['variant'], base_seq=a['seq'], test_seq=b['seq'])
        for key in METRICS:
            row[key+'_base'], row[key+'_test'] = a[key], b[key]
            row[key+'_saved'] = round(a[key]-b[key], 5)
            row[key+'_saved_pct'] = round(100*(1-b[key]/a[key]), 3)
        row.update({k:diff[k] for k in ('request_equal','file_equal','video_equal','audio_equal',
                                        'ssim_frames','ssim_mean','ssim_min')})
        rows.append(row)
    return rows


def analyze(root):
    plan = load(root/'plan.json')
    configs = {p.name:load(p/'config.json') for p in root.glob('A-*') if p.name in plan['variants']}
    test, key, value = settings(plan, configs)
    order = configs[BASE]['order']
    samples, identities = {}, []
    for name, expected in [(BASE,None),(test,value)]:
        folder = root/name
        ranks = rank_check.check_directory(folder, order)
        ensure(ranks == load(folder/'rank.json'), 'rank verification failed')
        workers = ranks['workers']
        identities.append([(w['index'],w['uuid'],w['pci_bus_id']) for w in workers])
        check_workers(workers, load(folder/'audit.json')['workers'], key, expected, order)
    ensure(identities[0] == identities[1], 'physical devices changed')
    first, second = plan['variants']
    for name in (BASE, test):
        samples[name] = inspect(root/name, [int(i) for i in order.split(',')])
        ensure(configs[name]['start_epoch'] < configs[name]['ready_epoch'] <= samples[name]['warm1']['start_epoch'],
               f'{name} invalid startup window')
    ensure(max(r['end_epoch'] for r in samples[first].values()) <= configs[second]['start_epoch'],
           'groups overlap or differ from planned run order')
    ensure(all(samples[first][s]['seq'] + samples[second][s]['seq'] == 8 for s in SCENES),
           'expected reverse order of the three hot shots')
    ensure(len({r['job'] for batch in samples.values() for r in batch.values()}) == 2*len(SHOTS),
           'duplicated job IDs')
    paired = pair(root, samples[BASE], samples[test])
    summaries = {name:summary(rows) for name,rows in samples.items()}
    saved = {metric:round(100*(1-summaries[test]['totals'][metric]/base),3)
             for metric,base in summaries[BASE]['totals'].items()}
    return dict(ok=True, base=BASE, test=test, override={key:value}, order=order,
                launch_order=plan['variants'], summary=summaries,
                total_saved_pct=saved, paired=paired, samples=samples)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    report = analyze(root)
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    export(root, 'protocol', report['paired'])
    (root/'protocol.json').write_text(payload+'\n')
    for name, group in report['summary'].items():
        print(name, 'hot median', group['medians'], 'hot totals', group['totals'], 'peak MiB', group['peak_mib'])
    print('total saved %', report['total_saved_pct'])
    for row in report['paired']:
        print(row['shot'], 'saved s', row['api_s_saved'], 'SSIM', row['ssim_mean'],
              'pixels equal', row['video_equal'], 'PCM equal', row['audio_equal'])
