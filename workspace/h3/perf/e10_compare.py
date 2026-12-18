"""Validate an isolated E10 trial against its original E9 requests. No CUDA calls."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import e9_compare as e9
import e9_media
from report import ensure, load
import telemetry

BASE, TEST = 'A-default', 'A-adaptive'
POLICY = {'19904': 4, '17344': 2, '17376': 2}
TOKENS = {'standard': {19904}, 'short': {17344, 17376}, 'small': {8992}}
PICK = re.compile(r'E10_PICK pid=(\d+) tokens=(\d+) chunks=(\d+)(?=E10_PICK |E9_TP |\b)')
SHARED = ('run.py', 'client.py', 'e9_pipeline.py', 'serve_fl2va_4gpu.sh', 'preflight.py')


def plans(root, trial):
    header = load(root/'plan.json')
    if trial:
        specs = {TEST: [dict(r, mode='auto') for r in e9.plan(BASE)]}
        policy = load(root/TEST/'policy.json')
        ensure(policy == POLICY and all(type(v) is int for v in policy.values()), 'wrong pilot policy')
    else:
        specs = {name: e9.plan(name) for name in e9.VARIANTS}
    ensure(header['e9'] == specs and header['variants'] == list(specs)
           and header['orders'] == {'A': e9.ORDER, 'B': '0,1,3,4'}
           and header['gpu_group'] == 'numa0', 'unexpected experiment plan')
    return specs


def provenance(root):
    versions = load(root/'versions.json')
    adapter = load(root/'inputs/FrameTurbo4.verified.json')
    ensure(adapter['sha256_verified'] is True and adapter['hash_verified'] is True
           and re.fullmatch('[a-f0-9]{64}', adapter['sha256']), 'unverified adapter')
    ensure(versions['model_revision'] and versions['packages'], 'missing model or package revision')
    scripts = {}
    for name in SHARED:
        scripts[name] = hashlib.sha256((root/'scripts'/name).read_bytes()).hexdigest()
        ensure(versions['scripts_sha256'][name] == scripts[name], 'source mismatch for '+name)
    return dict(model=versions['model_revision'], packages=versions['packages'], adapter=adapter,
                scripts=scripts, hardware=hashlib.sha256((root/'gpus.csv').read_bytes()).hexdigest())


def decision(block, pids, seq, expected):
    # Two workers' writes can be adjacent. Separate the marker before parsing E9 receipts.
    tokens = e9.receipts(block.replace('E10_PICK', ' E10_PICK'), pids, 'auto', seq)
    ensure(tokens == expected, f'E10 token mismatch at request {seq}')
    chunks = POLICY.get(str(tokens), 1)
    found = sorted(tuple(map(int, match)) for match in PICK.findall(block))
    ensure(block.count('E10_PICK') == 4 and found == [(pid, tokens, chunks) for pid in sorted(pids)],
           f'E10 chunk or worker mismatch at request {seq}')
    return chunks


def media_check(path, spec, timing, frames, samples):
    media = e9_media.inspect(path, spec['width'], spec['height'], frames)
    ensure(media['ok'] and media['sha256'] == timing['sha256'], f"{spec['name']}: {media['issues']}")
    ensure(media['audio']['samples_per_channel'] == samples, 'decoded PCM length mismatch')
    return media


def summary(rows):
    result = []
    for case in e9.SHAPES:
        batch = [r for r in rows if r['case'] == case]
        hot = [r for r in batch if not r['warmup']]
        row = dict(case=case, n=len(hot), api_wins=sum(r['api_s_base'] > r['api_s_test'] for r in hot),
                   checked=len(batch), exact=sum(all(r[k] for k in ('file_equal', 'video_equal', 'audio_equal'))
                                                 for r in batch))
        for key in ('api_s', 'stage_s', 'gpu_wh'):
            a, b = (mean(r[key+'_'+label] for r in hot) for label in ('base', 'test'))
            row.update({key+'_base': round(a, 6), key+'_test': round(b, 6),
                        key+'_saved': round(a-b, 6), key+'_saved_pct': round(100*(1-b/a), 4)})
        result.append(row)
    return result


def analyze(trial, reference):
    ensure(trial != reference, 'expected independent trial and baseline')
    ensure(load(trial/'plan.json')['base'] == reference.name, 'wrong E9 reference')
    context = provenance(reference)
    ensure(provenance(trial) == context, 'source, model, adapter, package or hardware changed')
    coordinator = e9.e9_overlay.LIB/'vllm_omni/diffusion/distributed/parallel_state.py'
    ensure(hashlib.sha256(coordinator.read_bytes()).hexdigest() ==
           '1ac64fad015d04b4efdf262c900c9e8aa75cfa35d690f3b8d10b3ce4e2fa349e', 'unexpected TP mapping')
    launches, baseline, token_ref, jobs, rows = {}, {}, {}, set(), []
    launch_context, end = None, 0
    for root in (reference, trial):
        for variant, specs in plans(root, root == trial).items():
            folder = root/variant
            cfg, ranks, blocks, source = e9.launch(folder, specs)
            cmd = cfg['cmd']
            ensure(Path(cmd[cmd.index('--lora-path')+1]).name == context['adapter']['file'], 'adapter mismatch')
            workers = ranks['workers']
            pids = [w['pid'] for w in workers]
            cards = [(w['index'], w['uuid'], w['pci_bus_id']) for w in workers]
            ensure(launch_context is None or launch_context == (cmd, cards), 'launch or GPU mismatch')
            launch_context = cmd, cards
            ensure(end <= cfg['start_epoch'] < cfg['ready_epoch'] and cfg['ready_s'] > 0, 'overlapping launches')
            end = cfg['ready_epoch']
            expected = 4*len(specs) if variant == TEST else 0
            ensure((folder/'server.log').read_text(errors='replace').count('E10_PICK') == expected,
                   'unexpected E10 decision outside request')
            series = telemetry.read(folder/'telemetry.csv', ranks['order'])
            details = {}
            launches[variant] = dict(ready_s=cfg['ready_s'], source_sha256=source, requests=details)
            for seq, (spec, block) in enumerate(zip(specs, blocks, strict=True), 1):
                name, case, shot = spec['name'], spec['case'], spec['shot']
                key = case, shot
                path = folder/name
                timing, req, frames, stage, samples = e9.check_request(path, spec, seq, block, cmd, end)
                end = timing['end_epoch']
                ensure(timing['job'] not in jobs, 'duplicated job')
                jobs.add(timing['job'])
                stats, metrics = telemetry.summarize(series, timing)
                ensure(all(s['busy'] > 0 and s['peak_mib'] > 0 and math.isfinite(s['mean_w'])
                           and s['mean_w'] > 0 for s in stats.values()), 'incomplete telemetry')
                details[name] = dict(devices=stats, job=timing['job'])
                if variant != TEST:
                    tokens = e9.receipts(block, pids, spec['mode'], seq)
                    if variant != BASE:
                        ensure(tokens in TOKENS[case], 'unexpected reference token count')
                        # E9 did not run dual4 on the second standard warmup.
                        if spec['mode'] == 'dual4' or (variant == 'A-boundary' and shot == 'warm2'):
                            ensure(key not in token_ref, 'duplicate token reference')
                            token_ref[key] = tokens
                if variant != BASE:
                    ensure(baseline[key]['req'] == req, 'unpaired request')
                if variant not in (BASE, TEST):
                    continue

                mp4 = path/'h3.mp4'
                times = dict(api_s=timing['api_s'], stage_s=round(stage, 7), encode_s=timing['encode_s'], **metrics)
                details[name]['media'] = media_check(mp4, spec, timing, frames, samples)
                if variant == BASE:
                    baseline[key] = dict(req=req, path=mp4, times=times, length=(frames, samples))
                    continue
                ensure(key in token_ref, 'missing reference tokens')
                chunks = decision(block, pids, seq, token_ref[key])
                base = baseline[key]
                ensure(base['length'] == (frames, samples), 'different media lengths')
                diff = e9_media.compare(base['path'], mp4, frames)
                row = dict(case=case, seq=seq, shot=shot, warmup=spec['warmup'], width=spec['width'],
                           height=spec['height'], requested_frames=spec['num_frames'], frames=frames,
                           audio_samples=samples, tokens_per_rank=token_ref[key], chunks=chunks)
                for metric in times:
                    row[metric+'_base'], row[metric+'_test'] = base['times'][metric], times[metric]
                rows.append(dict(**row, **diff))
            print(variant, len(specs), 'requests checked', flush=True)
    ensure(len({v['source_sha256'] for v in launches.values()}) == 4, 'duplicate overlay source')
    ensure(len(rows) == len(token_ref) == len(baseline) == 11 and
           set(token_ref.values()) == set().union(*TOKENS.values()), 'incomplete pilot')
    return dict(policy=POLICY, provenance=context, launches=launches, samples=rows, summary=summary(rows))


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial_root', type=Path)
    parser.add_argument('e9_root', type=Path)
    args = parser.parse_args()
    trial = args.trial_root.resolve()
    result = analyze(trial, args.e9_root.resolve())
    (trial/'e10.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    (trial/'e10-samples.csv').write_text(e9.table(result['samples']))
    print(e9.table(result['summary']))
