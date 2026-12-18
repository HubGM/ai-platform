"""Verify and combine two independent E2 sessions with opposite launch orders.

Run protocol_compare.py in each session first. This tool checks the source
files and cached comparisons offline and writes only to the second session.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import protocol_compare as single
import rank_check
from report import SCENES, SHOTS, ensure, load


BASE = single.BASE
TOTALS = ('api_s', 'engine_s', 'gpu_wh')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_round(root):
    report = load(root/'protocol.json')
    plan = load(root/'plan.json')
    configs = {p.name:load(p/'config.json') for p in root.glob('A-*') if p.name in plan['variants']}
    test, key, value = single.settings(plan, configs)
    order = configs[BASE]['order']
    ensure(report['ok'] and report['base'] == BASE and report['test'] == test and
           report['override'] == {key:value} and report['order'] == order and
           report['launch_order'] == plan['variants'], 'report disagrees with plan')
    versions = load(root/'versions.json')
    context = dict(cmd=configs[BASE]['cmd'], adapter=digest(root/'inputs/FrameTurbo4.verified.json'),
                   model=versions['model_revision'], packages=versions['packages'])
    end = 0
    for group in plan['variants']:
        folder = root/group
        ranks = rank_check.check_directory(folder, order)
        ensure(ranks == load(folder/'rank.json'), 'rank evidence changed')
        workers = ranks['workers']
        cards = [(w['index'],w['uuid'],w['pci_bus_id']) for w in workers]
        ensure(context.setdefault('cards', cards) == cards, 'GPU mismatch')
        single.check_workers(workers, load(folder/'audit.json')['workers'], key,
                             configs[group]['nccl_override'].get(key), order)
        ensure(end <= configs[group]['start_epoch'], 'overlapping launches')
        times = single.sequence(folder)
        ensure(configs[group]['start_epoch'] < configs[group]['ready_epoch'] <= times[0]['start_epoch'],
               'invalid launch time')
        end = times[-1]['end_epoch']
        for timing in times:
            shot = timing['shot']
            row = report['samples'][group][shot]
            ensure(all(row[k] == val for k,val in timing.items()), 'timing changed')
            media = row['media']
            ensure(media['ok'] and row['sha256'] == media['sha256'] == digest(folder/shot/'h3.mp4'),
                   f'{shot} source video changed')
            req = load(folder/shot/'request.json')
            request_hash = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()
            ensure(request_hash == media['request_sha256'] and
                   req['sha256'] == digest(root/'inputs'/Path(req['image']).name), f'{shot} input changed')
    return dict(report=report, context=context, start=configs[plan['variants'][0]]['start_epoch'], end=end)


def public_row(number, report, shot, saved):
    """Build a strict allowlist of public labels, numbers and comparison flags."""
    test = report['test']
    a,b = [report['samples'][k][shot] for k in (BASE,test)]
    row = dict(round=number, first=report['launch_order'][0], shot=shot,
               base=BASE, test=test, base_seq=a['seq'], test_seq=b['seq'])
    for key in single.METRICS:
        x,y = a[key],b[key]
        ensure(all(type(n) in (int,float) and math.isfinite(n) and n > 0 for n in (x,y)),
               'invalid measurement')
        row[key+'_base'], row[key+'_test'] = x,y
        row[key+'_saved'] = round(x-y,5)
        row[key+'_saved_pct'] = round(100*(1-y/x),3)
    diff = b['media']['vs_default']
    ensure(diff['reference_sha256'] == a['sha256'] and diff['request_equal'] is True,
           'comparison references another input or video')
    ensure(diff['file_equal'] == (a['sha256'] == b['sha256']), 'inconsistent MP4 comparison')
    for key in ('request_equal','file_equal','video_equal','audio_equal'):
        ensure(type(diff[key]) is bool, 'invalid media flag')
        row[key] = diff[key]
    ensure(diff['ssim_frames'] == 124 and -1 <= diff['ssim_min'] <= diff['ssim_mean'] <= 1, 'invalid SSIM')
    for key in ('ssim_frames','ssim_mean','ssim_min'):
        row[key] = diff[key]
    ensure(all(row[k] == saved[k] for k in row if k not in ('round','first')), 'stale paired data')
    return row


def totals(rows):
    summary = {}
    for key in TOTALS:
        a,b = [round(math.fsum(r[key+'_'+side] for r in rows),5) for side in ('base','test')]
        summary[key] = dict(base=a, test=b, saved=round(a-b,5), saved_pct=round(100*(1-b/a),3))
    return summary


def combine(first, second):
    a,b = first['report'],second['report']
    ensure(first['end'] <= second['start'], 'sessions overlap or are not chronological')
    ensure(first['context'] == second['context'], 'device, command, adapter, model or software mismatch')
    ensure(all(a[k] == b[k] for k in ('base','test','order','override')), 'different experiment settings')
    ensure(a['launch_order'] == b['launch_order'][::-1], 'expected reversed launch order')
    test = a['test']
    jobs, rows = set(), []
    for number, report in enumerate((a,b),1):
        for name in (BASE,test):
            samples = report['samples'][name]
            for shot in SHOTS:
                sample = samples[shot]
                ensure(sample['job'] not in jobs, 'reused job ID')
                jobs.add(sample['job'])
                ensure(sample['media']['request_sha256'] == a['samples'][BASE][shot]['media']['request_sha256'],
                       f'{shot} request mismatch')
            ensure(sorted(samples[s]['seq'] for s in SCENES) == [3,4,5], 'invalid hot-shot sequence')
        base_rows, test_rows = report['samples'][BASE], report['samples'][test]
        ensure(all(base_rows[s]['seq'] + test_rows[s]['seq'] == 8 for s in SCENES),
               'expected opposite hot-shot order within session')
        paired = {r['shot']:r for r in report['paired']}
        ensure(len(report['paired']) == len(SCENES) and set(paired) == set(SCENES), 'incomplete pairs')
        rows.extend(public_row(number,report,s,paired[s]) for s in SCENES)
    repeated = {}
    for name in (BASE,test):
        left,right = a['samples'][name],b['samples'][name]
        ensure(all(left[s]['seq'] + right[s]['seq'] == 8 for s in SCENES),
               'expected opposite hot-shot order across sessions')
        repeated[name] = {s:left[s]['sha256'] == right[s]['sha256'] for s in SHOTS}
    for row in rows:
        row['base_repeat_equal'] = repeated[BASE][row['shot']]
        row['test_repeat_equal'] = repeated[test][row['shot']]
    return dict(base=BASE, test=test, override=a['override'], order=a['order'],
                launch_orders=[a['launch_order'], b['launch_order']], repeat_file_equal=repeated,
                rounds=[totals(rows[:3]),totals(rows[3:])], totals=totals(rows), paired=rows)


def public_csv(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    args = parser.parse_args()
    first, second = args.first.resolve(), args.second.resolve()
    ensure(first != second, 'expected two distinct sessions')
    result = combine(read_round(first),read_round(second))
    payload = json.dumps(result, indent=2, allow_nan=False)
    table = public_csv(result['paired'])
    (second/'repeat.json').write_text(payload+'\n')
    (second/'repeat.csv').write_text(table, newline='')
    print('hot totals', result['totals'])
    print('matching MP4s', result['repeat_file_equal'])
