"""Connect saved calibration evidence to the actual E11 replay without launching CUDA."""
import argparse
import hashlib
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import client
import e11_bench
import e11_cache
import e11_compare
import e11_tune
from e9_compare import table
from report import ensure, load


def calibration(folder):
    plan = load(folder/'plan.json')
    ensure(plan['order'] == [0,3,1,4] and plan['iters'] == 12 and plan['warmup'] == 3
           and load(folder/'preflight.json')['status'] == 'PASS', 'invalid calibration plan')
    for name in e11_tune.FILES:
        ensure(hashlib.sha256((folder/'scripts'/name).read_bytes()).hexdigest() == plan['sources'][name],
               'worker hash mismatch')
    key = e11_cache.fingerprint(e11_tune.ROOT, plan['sources'], (folder/'gpus.csv').read_text(),
                                (folder/'topology.txt').read_text())
    ensure(plan['key'] == key, 'stale calibration')
    raw = [load(folder/f'rank{rank}.json') for rank in range(4)]
    entries, measures, trials = e11_bench.summarize(raw, plan['tune'], plan['iters'])
    ensure({str(k): v for k, v in entries.items()} == load(folder/'selection.json'), 'unexpected selection')
    ensure(table(measures) == (folder/'summary.csv').read_text() and
           table(trials) == (folder/'trials.csv').read_text(), 'timing evidence changed')
    for row in measures:
        picked = entries[row['tokens']]
        row['chosen'] = all(picked[k] == row[k] for k in ('chunks','reuse'))
    return key, entries, measures, trials


def matched(rows):
    """Compare only paired, hot, same-block-count controls. Positive change = time saved."""
    by_case = {}
    for row in rows:
        if row['warmup'] or not row['hit'] or row['chunks'] == 1:
            continue
        pair = by_case.setdefault(row['case'], {}).setdefault(row['shot'], {})
        ensure(row['reuse'] not in pair, 'duplicate reuse decision')
        pair[row['reuse']] = row
    result = []
    for case, shots in by_case.items():
        for shot, pair in shots.items():
            ensure(set(pair) == {True,False}, 'incomplete reuse pair')
            a, b = pair[False], pair[True]
            ensure(all(a[k] == b[k] for k in ('tokens_per_rank','chunks','base_seq')), 'unmatched control')
            diff = dict(case=case, shot=shot, tokens=a['tokens_per_rank'], chunks=a['chunks'],
                        both_exact=all(x[k] for x in (a,b) for k in ('file_equal','video_equal','audio_equal')))
            for metric in ('api_s','stage_s','peak_mib','gpu_wh'):
                cat, reuse = (x[metric+'_test'] for x in (a,b))
                diff.update({metric+'_cat':cat, metric+'_reuse':reuse, metric+'_saved':round(cat-reuse,7)})
            result.append(diff)
    return result


def check_fill(folder, key, rows):
    """Keep the post-replay calibration separate from the table used for inference."""
    missing = {r['tokens_per_rank'] for r in rows if not r['hit']}
    new_key, entries, measures, trials = calibration(folder)
    ensure(new_key == key and missing and set(entries) == missing,
           'supplemental calibration does not match replay misses or environment')
    return {'miss': measures, 'miss-trials': trials}


def verify(root, folder, replay, fill=None):
    key, entries, measures, trials = calibration(folder)
    specs, policy = e11_compare.plans(root)
    report = load(root/'e11.json')
    ensure(key == report['provenance']['key'] == load(root/'plan.json')['key']
           and report['policy'] == policy == {k:entries[int(k)] for k in policy}, 'policy provenance mismatch')
    inputs = {shot:(hashlib.sha256(image).hexdigest(), prompt, str(seed+4096))
              for shot, _, image, prompt, seed in client.replay(replay)}
    for variant, rows in specs.items():
        for row in rows:
            req = load(root/variant/row['name']/'request.json')
            ensure(inputs[row['shot']] == (req['sha256'], req['fields']['prompt'], req['fields']['seed']),
                   'input or seed offset mismatch')
    rows = report['samples']
    ensure((root/'e11-samples.csv').read_text() == table(rows), 'replay CSV changed')
    ensure(rows and all(r['file_equal'] and r['video_equal'] and r['audio_equal']
                        and r['ssim_frames'] == r['frames'] and r['ssim_min'] == 1 for r in rows),
           'non-identical output, inspect e11-samples.csv')
    ensure(all((r['tokens_per_rank'] in entries) == r['hit'] for r in rows), 'miss present in calibration')
    result = {'layers': measures, 'trials': trials, 'reuse': matched(rows)}
    if fill is not None:
        result.update(check_fill(fill, key, rows))
    return result


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--tune', type=Path, required=True)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--fill', type=Path, help='separate calibration of the replay misses')
    args = parser.parse_args()
    data = verify(args.root, args.tune, args.replay, args.fill)
    for name, rows in data.items():
        (args.root/f'e11-{name}.csv').write_text(table(rows))
    print(table(data['reuse']))
