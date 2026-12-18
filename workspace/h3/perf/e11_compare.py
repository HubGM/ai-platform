"""Verify the two E11 FL2VA launches and their matched reuse controls offline."""
import argparse
import csv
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
import e10_compare as e10
import e11_cache
import e11_run
import e11_tune
import quality
from report import ensure, load
import telemetry

BASE, TEST = 'A-default', 'A-buffer'
LENGTHS = {'standard': 19904, 'medium': 12128}
PICK = re.compile(r'E11_PICK pid=(\d+) tokens=(\d+) chunks=(\d+) reuse=([01]) hit=([01])(?=E11_PICK |E9_TP |\b)')


def plans(root):
    header = load(root/'plan.json')
    specs = {v: e11_run.plan(v) for v in (BASE, TEST)}
    ensure(header['variants'] == [BASE, TEST] and header['e9'] == specs
           and header['orders'] == {'A': e9.ORDER, 'B': '0,1,3,4'}
           and header['gpu_group'] == 'numa0' and header['seed_offset'] == e11_run.SEED_OFFSET == 4096
           and e11_cache.SHA.fullmatch(header['key']), 'unexpected E11 plan')
    policy = load(root/TEST/'policy.json')
    ensure(set(map(str, LENGTHS.values())) == policy.keys(), 'wrong E11 policy lengths')
    e11_cache._document(header['key'], {int(k): v for k, v in policy.items()})
    ensure(all(r['chunks'] > 1 and r['median_ms'] <= .99*r['baseline_ms'] for r in policy.values()),
           'unqualified E11 split')
    return specs, policy


def decision(block, pids, seq, spec, policy):
    """Require agreement among schedule, actual rows, cache, and all four worker receipts."""
    mode, case = spec['mode'], spec['case']
    tokens = e9.receipts(block.replace('E11_PICK', ' E11_PICK'), pids, mode, seq)
    hit = str(tokens) in policy
    ensure(32 <= tokens <= 65536 and tokens % 32 == 0, 'unexpected E11 row count')
    if case == 'miss':
        ensure(mode == 'tuned' and not hit, 'expected an uncached E11 request')
        chunks, reuse = 1, False
    else:
        ensure(hit and mode in ('tuned', 'toggle') and LENGTHS.get(case) == tokens, 'E11 token mismatch')
        row = policy[str(tokens)]
        chunks, reuse = row['chunks'], row['reuse']
        if mode == 'toggle' and chunks > 1:
            reuse = not reuse
    found = sorted(tuple(map(int, match)) for match in PICK.findall(block))
    ensure(block.count('E11_PICK') == 4
           and found == [(pid, tokens, chunks, int(reuse), int(hit)) for pid in sorted(pids)],
           f'E11 decision mismatch at request {seq}')
    return dict(tokens_per_rank=tokens, chunks=chunks, reuse=reuse, hit=hit)


def compare_media(base, test):
    """Reuse verified decoded hashes, measuring actual SSIM for every frame of every pair."""
    a, b = (dict(item['media'], path=str(item['path']), issues=[]) for item in (base, test))
    ensure(all(a['video'][k] == b['video'][k] for k in ('width', 'height', 'frames', 'fps', 'pix_fmt'))
           and a['audio']['samples_per_channel'] == b['audio']['samples_per_channel'], 'media shape changed')
    quality.compare(Path('.'), b, a)
    ensure(b['ok'], f"failed SSIM check {b['issues']}")
    diff = b['vs_default']
    ensure(diff['ssim_frames'] == a['video']['frames']
           and all(math.isfinite(diff[k]) for k in ('ssim_mean', 'ssim_min')), 'incomplete SSIM')
    return {k: diff[k] for k in ('file_equal', 'video_equal', 'audio_equal', 'ssim_mean', 'ssim_min',
                                 'ssim_frames', 'ssim_min_frame')}


def summary(rows):
    """Count warmups for integrity. Only matched measured shots contribute to timing."""
    result = []
    for case, mode in dict.fromkeys((r['case'], r['mode']) for r in rows):
        batch = [r for r in rows if (r['case'], r['mode']) == (case, mode)]
        hot = [r for r in batch if not r['warmup']]
        entry = dict(case=case, mode=mode, n=len(hot), checked=len(batch),
                     exact=sum(all(r[k] for k in ('file_equal', 'video_equal', 'audio_equal')) for r in batch),
                     api_wins=sum(r['api_s_test'] < r['api_s_base'] for r in hot))
        for key in ('api_s', 'stage_s', 'gpu_wh'):
            a, b = (mean(r[key+'_'+label] for r in hot) if hot else None for label in ('base', 'test'))
            entry[key+'_base'] = round(a, 6) if hot else None
            entry[key+'_test'] = round(b, 6) if hot else None
            entry[key+'_saved_pct'] = round(100*(1-b/a), 4) if hot else None
        result.append(entry)
    return result


def provenance(root):
    """Reconstruct the tuning key from archived hardware and sources without reading a mutable cache."""
    context = e10.provenance(root)
    hashes = load(root/'versions.json')['scripts_sha256']
    for name in (*e11_tune.FILES, 'e11_tune.py', 'e9_overlay.py', 'e11_run.py', 'e11_dispatch.py'):
        digest = hashlib.sha256((root/'scripts'/name).read_bytes()).hexdigest()
        ensure(digest == hashes[name], 'source mismatch for '+name)
        context['scripts'][name] = digest
    sources = {name: hashes[name] for name in e11_tune.FILES}
    sources.update(e9.e9_overlay.PINS)
    # provenance.save uses a different query order and includes units.
    rows = list(csv.reader((root/'gpus.csv').read_text().splitlines(), skipinitialspace=True))[1:]
    gpus = ''.join(', '.join([i, uuid, bus, model, driver, watts.split()[0]])+'\n'
                   for i, model, uuid, bus, _, watts, driver in rows)
    key = e11_cache.fingerprint(e11_tune.ROOT, sources, gpus, (root/'topology.txt').read_text())
    ensure(key == load(root/'plan.json')['key'], 'E11 cache fingerprint mismatch')
    context['key'] = key
    coordinator = e9.e9_overlay.LIB/'vllm_omni/diffusion/distributed/parallel_state.py'
    ensure(hashlib.sha256(coordinator.read_bytes()).hexdigest() ==
           '1ac64fad015d04b4efdf262c900c9e8aa75cfa35d690f3b8d10b3ce4e2fa349e', 'unexpected TP mapping')
    return context


def analyze(root):
    schedules, policy = plans(root)
    context = provenance(root)

    launch_context, end = None, 0
    jobs, inputs, baseline, paired, launches, rows = set(), {}, {}, set(), {}, []
    for variant, specs in schedules.items():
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
        log = (folder/'server.log').read_text(errors='replace')
        ensure('E10_PICK' not in log and log.count('E11_PICK') == (4*len(specs) if variant == TEST else 0),
               'unexpected dispatch markers')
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
            devices, metrics = telemetry.summarize(series, timing)
            ensure(all(s['busy'] > 0 and s['peak_mib'] > 0 and math.isfinite(s['mean_w'])
                       and s['mean_w'] > 0 for s in devices.values()), 'incomplete telemetry')
            times = dict(api_s=timing['api_s'], stage_s=round(stage, 7), encode_s=timing['encode_s'], **metrics)
            mp4 = path/'h3.mp4'
            media = e10.media_check(mp4, spec, timing, frames, samples)
            details[name] = dict(devices=devices, job=timing['job'], media=media)
            if variant == BASE:
                e9.receipts(block, pids, 'default', seq)
                ensure(key not in baseline, 'duplicate baseline')
                identity = req['sha256'], req['fields']['prompt'], req['fields']['seed']
                ensure(inputs.setdefault(shot, identity) == identity, 'input changed across shapes')
                baseline[key] = dict(req=req, path=mp4, media=media, times=times, seq=seq)
                continue

            mode = spec['mode']
            ensure(key in baseline and baseline[key]['req'] == req, 'unpaired request')
            ensure((key, mode) not in paired, 'duplicate test request')
            paired.add((key, mode))
            pick = decision(block, pids, seq, spec, policy)
            base = baseline[key]
            diff = compare_media(base, dict(path=mp4, media=media))
            row = dict(case=case, mode=mode, seq=seq, base_seq=base['seq'], shot=shot, warmup=spec['warmup'],
                       width=spec['width'], height=spec['height'], requested_frames=spec['num_frames'],
                       frames=frames, audio_samples=samples, **pick)
            for metric in times:
                row[metric+'_base'], row[metric+'_test'] = base['times'][metric], times[metric]
            rows.append(dict(**row, **diff))
        print(variant, len(specs), 'requests checked', flush=True)

    ensure(launches[BASE]['source_sha256'] != launches[TEST]['source_sha256'], 'duplicate overlay source')
    expected = {(key, mode) for key in baseline
                for mode in (('tuned',) if key[0] == 'miss' else ('tuned', 'toggle'))}
    ensure(paired == expected, 'incomplete reuse controls')
    return dict(policy=policy, provenance=context, launches=launches, samples=rows, summary=summary(rows))


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root.resolve()
    result = analyze(root)
    (root/'e11.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    (root/'e11-samples.csv').write_text(e9.table(result['samples']))
    print(e9.table(result['summary']))
