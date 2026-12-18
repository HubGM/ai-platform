"""CPU-only E14.1 length prediction and measured TP/SP coverage.

Use the audited pairs as ground truth. Fit the non-prompt row count on hot
standard requests only. No prompts, request names, paths or digests are exported.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
from statistics import median_low


def local_counter():
    # Load just the matching tokenizer, offline. No model or CUDA runtime is needed.
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    from transformers import Qwen2TokenizerFast

    path = Path(__file__).resolve().parents[3] / 'models/MiniMax-H3/FL2VA/tokenizer'
    tokenizer = Qwen2TokenizerFast.from_pretrained(str(path), local_files_only=True)
    return lambda text: len(tokenizer(text, add_special_tokens=False)['input_ids'])


def flag(value):
    if value not in ('True', 'False'):
        raise ValueError('invalid boolean in paired results')
    return value == 'True'


def read_samples(root, count):
    with (root/'e14-pairs.csv').open(encoding='utf-8', newline='') as stream:
        pairs = list(csv.DictReader(stream))
    samples, keys, seen = [], set(), {'standard': set(), 'heldout': set()}
    for index, pair in enumerate(pairs, 1):
        if flag(pair['warmup']):
            continue
        order, case, name = pair['order'], pair['case'], pair['name']
        if (order not in ('forward', 'reverse') or case not in seen
                or not re.fullmatch(r'[a-zA-Z0-9_-]+', name) or (order, name) in keys):
            raise ValueError('unexpected or duplicate paired request')
        keys.add((order, name))
        folder = root/order/'A-service'
        fields = json.loads((folder/name/'request.json').read_bytes())['fields']
        text = fields['prompt']
        if not isinstance(text, str) or not text.strip():
            raise ValueError('empty prompt')
        seen[case].add(text)
        n, valid = int(pair['tokens_per_rank']), int(pair['sp_valid'])
        chunks, hit, route = int(pair['chunks']), flag(pair['hit']), pair['sp_transport']
        times = (float(pair['api_s_base']), float(pair['api_s_test']))
        if (n % 32 or not 0 < valid <= 2*n or route not in ('ce', 'native')
                or chunks not in (1, 2, 4, 8) or (chunks > 1 and not hit)
                or not all(math.isfinite(t) and t > 0 for t in times)):
            raise ValueError('invalid worker receipt or timing')
        # Use observed lengths, never predictions, to explain measured fallbacks.
        table = json.loads((folder/'policy.json').read_bytes())
        sp = json.loads((folder/'sp.json').read_bytes())
        if hit:
            tp_status = 'split' if chunks > 1 else 'cached_whole'
        else:
            tp_status = 'uncached_rows' if str(n) not in table else 'other_fallback'
        if route == 'ce':
            sp_status = 'ce'
        elif n != 19904:  # E13's measured SP implementation only accepts this layout.
            sp_status = 'unsupported_rows'
        elif valid not in sp['valid']:
            sp_status = 'unsupported_valid'
        else:
            sp_status = 'other_guard'
        samples.append(dict(pair_index=index, order=order, case=case, prompt_tokens=count(text),
                            sp_valid=valid, tokens_per_rank=n, hit=hit, chunks=chunks, tp_status=tp_status,
                            sp_transport=route, sp_status=sp_status, api_s_base=times[0], api_s_test=times[1]))
    if (not all(seen.values()) or seen['standard'] & seen['heldout']
            or len(seen['heldout']) != sum(s['case'] == 'heldout' for s in samples)):
        raise ValueError('expected distinct held-out prompts and a disjoint standard cohort')
    return samples


def predict(samples):
    """Use median_low for an integer offset even when the fit is imperfect."""
    fixed = median_low(s['sp_valid']-s['prompt_tokens'] for s in samples if s['case'] == 'standard')
    result = []
    for s in samples:
        valid = fixed + s['prompt_tokens']
        rows = ((valid + 63) // 64) * 32  # 64 aligned rows, split across two SP ranks
        result.append(dict(**s, fixed_rows=fixed, predicted_valid=valid, predicted_per_rank=rows,
                           valid_error=valid-s['sp_valid'], rows_error=rows-s['tokens_per_rank']))
    return result


def coverage(rows):
    result = []
    for case in ('standard', 'heldout'):
        cohort = [r for r in rows if r['case'] == case]
        for n in ['all', *sorted({r['tokens_per_rank'] for r in cohort})]:
            group = [r for r in cohort if n == 'all' or r['tokens_per_rank'] == n]
            base = sum(r['api_s_base'] for r in group)
            test = sum(r['api_s_test'] for r in group)
            result.append(dict(
                case=case, tokens_per_rank=n, requests=len(group),
                valid_misses=sum(r['valid_error'] != 0 for r in group),
                rows_misses=sum(r['rows_error'] != 0 for r in group),
                tp_hits=sum(r['hit'] for r in group), tp_split=sum(r['chunks'] > 1 for r in group),
                sp_ce=sum(r['sp_transport'] == 'ce' for r in group),
                sp_rows_fallback=sum(r['sp_status'] == 'unsupported_rows' for r in group),
                sp_valid_fallback=sum(r['sp_status'] == 'unsupported_valid' for r in group),
                sp_other_fallback=sum(r['sp_status'] == 'other_guard' for r in group),
                api_sum_base_s=round(base, 6), api_sum_test_s=round(test, 6),
                saved_pct=round(100*(1-test/base), 4)))
    return result


def analyze(root, count):
    rows = predict(read_samples(root, count))
    totals = coverage(rows)
    for name, data in [('lengths', rows), ('coverage', totals)]:
        with (root/f'e14-{name}.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    return totals


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    for row in analyze(args.root, local_counter()):
        print(row)
