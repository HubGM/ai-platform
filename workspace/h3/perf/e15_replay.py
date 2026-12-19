"""E15.5 matched native, E13 and E15 launches with a shared serial request protocol."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import math
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
if __name__ == '__main__':
    sys.path.insert(0, str(HERE))

import client
import e9_overlay
import e11_tune
import e14_analyze as previous
import e14_coverage
import e14_run
import e15_bench
import e15_overlay
import provenance
import run
from e15_shapes import MISSES, ORIGINAL, ROWS, rows_for
from report import ensure, load

VARIANTS = ('native', 'e13', 'e15')
ORDERS = {'forward': VARIANTS, 'reverse': VARIANTS[::-1]}
GROUP = 'numa0'
SERVICE = e14_run.TEST


def destination(trial, variant):
    ensure(variant in VARIANTS, 'unknown replay variant')
    return trial/(e14_run.BASE if variant == 'native' else SERVICE)


def fixtures(archive, replay):
    """Audit the baseline worker records, then freeze a separate natural-text cohort."""
    plans, context, table, sp = previous.metadata(archive, replay)
    old, inputs = load(archive/'prompts.json'), client.replay(replay)
    fresh = (HERE/'e15_prompts.txt').read_text().splitlines()
    longer = (HERE/'e15_long.txt').read_text().splitlines()
    novel = fresh + longer
    ensure(len(fresh) == 12 and len(longer) == 8 and len(set(novel)) == 20
           and all(t.strip() == t and t for t in novel)
           and set(novel).isdisjoint([*old, *(r[3] for r in inputs)]), 'overlapping prompt cohorts')
    count = e14_coverage.local_counter()
    fixed = set()
    observed = {}
    for order, specs in plans.items():
        folder = archive/order/SERVICE
        _, ranks, blocks = previous.launch(folder, len(specs))
        pids = [w['pid'] for w in ranks['workers']]
        for s, block in zip(specs, blocks, strict=True):
            req = load(folder/s['name']/'request.json')
            text = req['fields']['prompt']
            ensure(sha256(text.encode()).hexdigest() == s['prompt_sha256'], 'changed baseline prompt')
            standard = s['case'] == 'standard'
            rid, r = previous.route(block, pids, table, sp, standard)
            ensure(e15_overlay.route(block, pids, *e15_overlay.tables(table, sp, None, context['key']),
                                     standard) == (rid,r), 'E13 replay disagreement')
            v = r['sp_valid']
            ensure(rows_for(v) == r['tokens_per_rank'], 'E14 layout mismatch')
            if standard:
                fixed.add(v-count(text))
            else:
                observed[text] = v
    ensure(len(fixed) == 1 and set(observed) == set(old), 'missing E14 control or held-out input')
    offset = fixed.pop()
    ensure({v for v in observed.values() if v not in ORIGINAL} == {v for vv in MISSES.values() for v in vv}
           and all(offset+count(t) == v for t,v in observed.items()), 'E14 lengths changed')
    batches = {order:workload(inputs, old, fresh, longer, order, count, offset) for order in ORDERS}
    return inputs, batches, context['key'], table, sp


def workload(inputs, old, fresh, longer, order, count, offset):
    """Interleave old and new text. Every measured prompt has a fixed first frame and one seed."""
    rows = {name:(path, image, text, seed) for name,path,image,text,seed in inputs}
    specs, jobs = [], []
    rnd = list(ORDERS).index(order)

    def add(name, case, shot, index, text):
        path, image, _, seed = rows[shot]
        seed += (3+rnd)*65536 + index
        tokens = count(text)
        jobs.append((name, path, image, text, seed))
        specs.append(dict(name=name, case=case, shot=shot, warmup=name=='warm1', seed=seed,
                          width=1344, height=768, num_frames=120, image=path,
                          image_sha256=sha256(image).hexdigest(), prompt_sha256=sha256(text.encode()).hexdigest(),
                          prompt_tokens=tokens, predicted_valid=offset+tokens))

    add('warm1', 'standard', 'warm1', 0, rows['warm1'][2])
    for i in range(rnd, len(old), 2):
        add(f'returning-{i+1:02}', 'returning', 'aerial', i+1, old[i])
        if i < len(fresh):
            add(f'fresh-{i+1:02}', 'fresh', 'aerial', i+101, fresh[i])
        if i < len(longer):
            case = 'long' if i < 6 else 'boundary'
            add(f'{case}-{i+1:02}', case, 'aerial', i+201, longer[i])
    return specs, jobs


def predictions(batches):
    rows = []
    for order, (specs, _) in batches.items():
        for spec in specs:
            if spec['warmup']:
                continue
            v = spec['predicted_valid']
            n = rows_for(v)
            rows.append(dict(order=order, case=spec['case'], prompt_tokens=spec['prompt_tokens'],
                             predicted_valid=v, predicted_rows=n, e13_sp_length=v in ORIGINAL,
                             observed_sp_length=v in ORIGINAL or v in MISSES.get(n, ()),
                             grid_sp_length=n in ROWS))
    return rows


def verified(calibration, key):
    selection = e15_bench.audit(calibration)
    ensure(selection == load(calibration/'selection.json'), 'calibration selection changed')
    return e15_overlay.snapshot(selection, key)


def check_native(folder):
    ensure(folder.name == e14_run.BASE and not any((folder/name).exists() for name in (
        'e9-overlay', 'middleware', 'policy.json', 'sp.json', 'e15.json', 'schedule.json')),
        'unexpected native replay injection')


def launch(folder, jobs):
    # run.run performs the model, disk and GPU occupancy preflight on every launch.
    # Stock uses the ordinary client path, with no service loader or policy injection.
    if folder.name == e14_run.BASE:
        check_native(folder)
        run.run(folder, e14_run.BASE, jobs, False, False, group=GROUP)
    else:
        ensure(folder.name == SERVICE, 'unknown service folder')
        run.run(folder, SERVICE, [], False, False, group=GROUP, service=e14_run.exercise(jobs))


def execute(fixtures, extra):
    inputs, batches, key, policy, sp = fixtures
    root = e11_tune.OUTPUT/('e15-replay-'+run.stamp())
    root.mkdir(mode=0o700)
    run.note('replay',root)
    for order, variants in ORDERS.items():
        specs, _ = batches[order]
        for variant in variants:
            trial = root/order/variant
            folder = destination(trial, variant)
            folder.mkdir(parents=True)
            provenance.save(trial, inputs, run.GROUPS[GROUP]['B'])
            run.write(trial/'plan.json', dict(key=key, specs=specs, variant=variant, order=order))
            if variant == 'native':
                continue
            run.write(folder/'policy.json', policy)
            run.write(folder/'sp.json', sp)
            if variant == 'e15':
                run.write(folder/'e15.json', extra)
            e9_overlay.files(folder)
    for order, variants in ORDERS.items():
        jobs = batches[order][1]
        for variant in variants:
            folder = destination(root/order/variant, variant)
            ensure(not (root/'STOP').exists() and not (folder.parent/'STOP').exists()
                   and e11_tune.identity()[0] == key, 'stopped or changed environment')
            launch(folder, jobs)
            ensure(all((folder/j[0]/'timing.json').is_file() for j in jobs), 'incomplete replay')
            run.write(folder/'released.json', dict(released_epoch=time.time()))
    return root


def summary(pairs):
    """Use ratios of sums. Keep the original E15-vs-E13 columns for paired reports."""
    triple = any('native_api_s' in r for r in pairs)
    ensure(all(('native_api_s' in r) == triple for r in pairs), 'incomplete native records')
    variants = VARIANTS if triple else ('e13', 'e15')
    novel = ('fresh', 'long', 'boundary')
    hot = [r for r in pairs if not r['warmup']]
    ensure(hot and all(r['case'] in ('returning', *novel) for r in hot), 'unexpected cohort')
    rows = []
    for case in ('returning', *novel, 'new', 'all') if triple else ('returning', *novel, 'all'):
        batch = [r for r in hot if case in (r['case'], 'all') or (case == 'new' and r['case'] in novel)]
        if not batch:
            continue
        row = dict(case=case, pairs=len(batch), exact=sum(r['exact'] for r in batch),
                   prediction_errors=sum(r['predicted_valid'] != r['e15_sp_valid'] for r in batch))
        for variant in variants:
            row[variant+'_peak_mib'] = max(r[variant+'_peak_mib'] for r in batch)
        for variant in ('e13','e15'):
            row[variant+'_tp'] = sum(r[variant+'_chunks'] > 1 for r in batch)
            row[variant+'_sp'] = sum(r[variant+'_sp_transport'] == 'ce' for r in batch)
            row[variant+'_both'] = sum(r[variant+'_chunks'] > 1 and r[variant+'_sp_transport'] == 'ce'
                                      for r in batch)
        for metric in ('api_s', 'stage_s', 'gpu_wh'):
            totals = {}
            for variant in variants:
                values = [r[variant+'_'+metric] for r in batch]
                ensure(all(math.isfinite(v) and v > 0 for v in values), 'invalid measured '+metric)
                totals[variant] = math.fsum(values)
                row[variant+'_mean_'+metric] = totals[variant]/len(batch)
            row[metric+'_saved_pct'] = 100*(1-totals['e15']/totals['e13'])
            if triple:
                for variant in ('e13','e15'):
                    row[variant+'_vs_native_'+metric+'_saved_pct'] = 100*(1-totals[variant]/totals['native'])
        rows.append(row)
    return rows


def compare(order, spec, launches):
    """Check both optimized outputs independently against the same decoded stock output."""
    name = spec['name']
    sample = {v:launches[v][name] for v in VARIANTS}
    native, a, b = (sample[v] for v in VARIANTS)
    ensure(not native['route'] and native['req'] == a['req'] == b['req'] and
           all(a['route'][k] == b['route'][k] for k in ('tokens_per_rank', 'sp_valid')),
           'different requests, non-stock baseline or inconsistent layouts')
    row = dict(order=order, case=spec['case'], warmup=spec['warmup'], name=name,
               predicted_valid=spec['predicted_valid'], exact=True)
    for variant, item in sample.items():
        row.update({variant+'_'+k:v for k,v in {**item['route'], **item['metrics']}.items()})
        if variant == 'native':
            continue
        diff = previous.e11.compare_media(native, item)
        row.update({variant+'_vs_native_'+k:v for k,v in diff.items()})
        row['exact'] &= (all(diff[k] is True for k in ('file_equal','video_equal','audio_equal'))
                         and diff['ssim_frames'] == 124 and diff['ssim_min'] == 1)
    return row


def analyze(root, fixtures, extra):
    _, batches, key, policy, sp = fixtures
    pairs, starts, previous_end, environment, command = [], [], 0, None, None
    for order, variants in ORDERS.items():
        specs = batches[order][0]
        launches = {}
        for variant in variants:
            trial = root/order/variant
            folder = destination(trial, variant)
            ensure(load(trial/'plan.json') == dict(key=key, specs=specs, variant=variant, order=order),
                   'changed replay inputs')
            if variant == 'native':
                check_native(folder)
                tables = None, None
            else:
                expected = extra if variant == 'e15' else None
                ensure(load(folder/'policy.json') == policy and load(folder/'sp.json') == sp
                       and ((folder/'e15.json').exists() == (variant == 'e15'))
                       and (variant == 'e13' or load(folder/'e15.json') == extra), 'changed replay policy')
                tables = e15_overlay.tables(policy, sp, expected, key)
            current = previous.e11.provenance(trial)
            ensure(environment is None or current == environment, 'changed replay environment')
            environment = current
            for name in ('e15_replay.py','e15_overlay.py','e15_ce.py','e15_shapes.py','e13_sp.py',
                         'e13_runtime.py','e13_overlay.py','e14_analyze.py'):
                ensure((trial/'scripts'/name).read_bytes() == (HERE/name).read_bytes(), 'changed '+name)
            cfg, release, samples = previous.inspect_launch(folder, specs, *tables, verify_route=e15_overlay.route)
            ensure(previous_end < cfg['start_epoch'] and (command is None or command == cfg['cmd'])
                   and Path(cfg['cmd'][cfg['cmd'].index('--lora-path')+1]).name == current['adapter']['file'],
                   'overlapping or incompatible launches')
            command, previous_end = cfg['cmd'], release
            launches[variant] = samples
            starts.append(dict(order=order, variant=variant, ready_s=cfg['ready_s'],
                               first_api_s=samples['warm1']['metrics']['api_s']))
            run.note('checked',order,variant,len(samples))
        pairs.extend(compare(order, spec, launches) for spec in specs)
    totals = summary(pairs)
    (root/'starts.csv').write_text(previous.e9.table(starts))
    (root/'pairs.csv').write_text(previous.e9.table(pairs))
    (root/'summary.csv').write_text(previous.e9.table(totals))
    print(previous.e9.table(totals))
    ensure(len(pairs) == 35 and all(r['exact'] for r in pairs), 'failed exactness gate')


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--e14', type=Path, required=True)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--calibration', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--audit', type=Path)
    mode.add_argument('--gpu-group', choices=[GROUP])
    args = parser.parse_args()
    data = fixtures(args.e14, args.replay)
    if args.dry_run:
        print(previous.e9.table(predictions(data[1])), end='')
        return
    if not args.calibration:
        parser.error('a verified calibration is required')
    extra = verified(args.calibration, data[2])
    if args.audit:
        root = args.audit
    else:
        os.environ.pop('PYTHONPATH', None)
        os.environ['PYTHONNOUSERSITE'] = '1'
        with ExitStack() as stack:
            e11_tune.locked(stack)
            root = execute(data, extra)
    analyze(root, data, extra)
    if not args.audit:
        (run.ROOT/'logs/h3/perf/e15-replay-latest').write_text(root.name)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
