"""Recheck dual4 by observed row count from shareable E9 CSVs. No GPU or third-party imports.

This is an offline screen for follow-up trials. It never changes the serving policy.
"""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import sys


def review(samples, checks):
    baselines, groups, layers = {}, defaultdict(dict), defaultdict(dict)
    for row in samples:
        mode = row['mode']
        if mode not in ('default', 'dual4'):
            continue
        key = (row['case'], row['width'], row['height'], row['frames'])
        slot = key + (row['shot'],)
        if row['warmup'] not in ('True', 'False') or any(
                not 0 < float(row[k]) < math.inf for k in ('api_s', 'stage_s')):
            raise ValueError('invalid sample')
        target = baselines if mode == 'default' else groups[key + (int(row['tokens_per_rank']),)]
        if slot in target:
            raise ValueError('repeated sample')
        target[slot] = row
    for row in checks:
        group = layers[int(row['tokens'])]
        slot = int(row['layer']), int(row['rank'])
        if slot in group:
            raise ValueError('duplicated layer evidence')
        group[slot] = row
    expected = {(l, r) for l in (0, 24, 49) for r in range(4)}
    results = []
    for (case, w, h, frames, tokens), batch in sorted(groups.items()):
        if layers[tokens].keys() != expected:
            raise ValueError(f'incomplete rank/layer checks for {tokens}')
        exact = all(r['first_4'] == 'none' and all(int(r[k]) == 0 for k in (
                    'different_4', 'split_a', 'split_skip', 'split_b', 'split_final',
                    'single4_vs_serial', 'dual4_vs_serial')) for r in layers[tokens].values())
        hot = []
        media_exact = True
        for slot, row in batch.items():
            base = baselines[slot]
            if row['warmup'] != base['warmup'] or row['audio_samples'] != base['audio_samples']:
                raise ValueError('unmatched sample')
            media_exact &= all(row[k] == 'True' for k in ('file_equal', 'video_equal', 'audio_equal'))
            if row['warmup'] == 'False':
                hot.append((base, row))
        wins = sum(all(float(test[k]) < float(base[k]) for k in ('api_s', 'stage_s')) for base, test in hot)
        warm = len(batch) - len(hot)
        # A screening rule, not a statistical confidence bound.
        eligible = exact and media_exact and warm > 0 and wins == len(hot) >= 2
        results.append(dict(case=case, width=w, height=h, frames=frames, tokens_per_rank=tokens,
                            warmups=warm, hot=len(hot), wins=wins, bf16_exact=exact,
                            media_exact=media_exact, next_trial='dual4' if eligible else 'native'))
    if not results:
        raise ValueError('no dual4 candidates')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', type=Path)
    parser.add_argument('precision', type=Path)
    args = parser.parse_args()
    with args.samples.open(newline='') as a, args.precision.open(newline='') as b:
        summary = review(csv.DictReader(a), csv.DictReader(b))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(summary[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(summary)
