"""Recompute E15 calibration spend and amortization. Uses the standard library only."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import e15_budget
from e15_shapes import MISSES, ROWS, rows_for, unobserved

EXTRA_GRID = {v for n in ROWS for v in unobserved(n)}


def cost_rows(ledger, selected):
    names = ['tp', *(f'sp-{n}' for n in ROWS if any(rows_for(v)==n for v in selected))]
    if any(v not in MISSES.get(rows_for(v), ()) for v in selected) or len(set(selected)) != len(selected):
        raise ValueError('unexpected or repeated calibration')
    if set(ledger['stages']) != set(names):
        raise ValueError('incomplete cost ledger')
    result = []
    for name in names:
        stage = ledger['stages'][name]
        elapsed = stage['elapsed_s']
        workers = stage['workers_s']
        if stage['status'] != 'ok' or not 0 < workers <= elapsed < math.inf:
            raise ValueError('failed or inconsistent stage')
        n = sum(f'sp-{rows_for(v)}' == name for v in selected)
        result.append(dict(stage=name, sp_lengths=n, elapsed_s=elapsed, workers_s=workers,
                           four_gpu_hours=4*elapsed/3600))
    total = ledger['total_s']
    if not sum(r['elapsed_s'] for r in result) <= total < math.inf:
        raise ValueError('inconsistent total cost')
    result.append(dict(stage='total', sp_lengths=len(selected), elapsed_s=total,
                       workers_s=sum(r['workers_s'] for r in result), four_gpu_hours=4*total/3600))
    return result


def crossover(cost, gain):
    if not (math.isfinite(gain) and 0 <= cost < math.inf):
        raise ValueError('invalid cost or benefit')
    return math.ceil(cost/gain) if gain > 0 else None


def planning(budget):
    """Only prior data enter planning. No calibration is run by this function."""
    cases = []
    for horizon in (20,100,200,240,260,520,2000):
        proposal = e15_budget.plan(horizon, budget)
        lengths = proposal['lengths']
        cases.append(dict(horizon=horizon, budget_s=budget, selected=len(lengths),
                          selected_valid='|'.join(map(str,lengths)),
                          predicted_cost_s=proposal['predicted_cost_s'],
                          predicted_net_s=proposal['predicted_net_s']))
    return cases


def results(pairs, cost, horizon, prior_s, timed_s):
    if any(r['exact'] != 'True' or r['warmup'] not in ('True','False') for r in pairs):
        raise ValueError('invalid matched cohort')
    hot = [r for r in pairs if r['warmup']=='False']
    warm = [r for r in pairs if r['warmup']=='True']
    if (len(pairs) != 35 or len({r['name'] for r in hot}) != 33
            or Counter(r['order'] for r in hot) != dict(forward=17, reverse=16)
            or Counter(r['order'] for r in warm) != dict(forward=1, reverse=1)
            or any(r['case'] != 'standard' or r['name'] != 'warm1' for r in warm)
            or Counter(r['case'] for r in hot) != dict(returning=13, fresh=12, long=6, boundary=2)):
        raise ValueError('missing or duplicated requests')
    for r in pairs:
        n, v = int(r['e15_tokens_per_rank']),int(r['e15_sp_valid'])
        if (n != rows_for(v) or int(r['e13_tokens_per_rank']) != n or int(r['e13_sp_valid']) != v
                or any(r[k+'_sp_transport'] not in ('ce', 'native') for k in ('e13','e15'))
                or any(not 0 < float(r[k+'_api_s']) < math.inf for k in ('native','e13','e15'))):
            raise ValueError('bad request layout or elapsed time')
    new = [r for r in hot if r['case']!='returning']
    groups = dict(all=hot, new=new, returning=[r for r in hot if r['case']=='returning'],
                  prior_double_fallback=[r for r in hot if r['case']=='returning'
                                         and int(r['e13_tokens_per_rank'])==19936],
                  forward=[r for r in hot if r['order']=='forward'],
                  reverse=[r for r in hot if r['order']=='reverse'])
    rows = []
    for name, group in groups.items():
        if not group:
            raise ValueError('missing subgroup')
        native = [float(r['native_api_s']) for r in group]
        base = [float(r['e13_api_s']) for r in group]
        optimized = [float(r['e15_api_s']) for r in group]
        delta = [a-b for a,b in zip(base,optimized,strict=True)]
        # The hypothetical grid holds the 10 observed-prefix decisions fixed.
        # Count only uncalibrated, in-range prefixes. Never assume a failed shape will pass.
        extension = sum(int(r['e15_sp_valid']) in EXTRA_GRID for r in group)
        grid_cost = timed_s*len(EXTRA_GRID)
        grid_gain = prior_s*extension/len(group)
        rows.append(dict(group=name, n=len(group), native_s=mean(native), e13_s=mean(base),
                         e15_s=mean(optimized), saved_vs_native_pct=100*(1-sum(optimized)/sum(native)),
                         mean_increment_s=mean(delta), median_increment_s=median(delta),
                         wins_vs_e13=sum(x>0 for x in delta),
                         wins_vs_native=sum(a>b for a,b in zip(native,optimized,strict=True)),
                         calibration_s=cost, break_even_requests=crossover(cost,mean(delta)),
                         horizon=horizon, projected_net_s=horizon*mean(delta)-cost,
                         fixed_sp=sum(r['e13_sp_transport']=='ce' for r in group),
                         adaptive_sp=sum(r['e15_sp_transport']=='ce' for r in group),
                         possible_extra_grid_hits=extension,
                         estimated_grid_break_even=crossover(grid_cost,grid_gain),
                         estimated_extra_grid_cost_s=grid_cost,
                         estimated_extra_grid_net_s=horizon*grid_gain-grid_cost))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calibration',type=Path)
    parser.add_argument('--replay',type=Path)
    args = parser.parse_args()
    root = args.calibration
    plan = json.loads((root/'plan.json').read_bytes())
    proposal = plan['adaptive']
    selected = e15_budget.verify(proposal)
    costs = cost_rows(json.loads((root/'cost.json').read_bytes()),selected)
    def save(path, rows):
        with path.open('w',newline='') as out:
            csvout = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
            csvout.writeheader()
            csvout.writerows(rows)
    save(root/'calibration.csv', costs)
    save(root/'planning.csv', planning(proposal['budget_s']))
    print('measured calibration',costs[-1])
    if args.replay:
        selection = json.loads((root/'selection.json').read_bytes())
        if selection.get('adaptive') != proposal:
            parser.error('cost ledger and replay selection must have the same plan')
        if set(selected)!={int(v) for vv in MISSES.values() for v in vv}:
            parser.error('116-length grid comparison requires the 10-prefix calibration')
        for order in ('forward','reverse'):
            snap = args.replay/order/'e15/A-service/e15.json'
            if json.loads(snap.read_bytes())['selection'] != selection:
                parser.error('replay used a different calibration')
        with (args.replay/'pairs.csv').open() as src:
            rows = results(list(csv.DictReader(src)),costs[-1]['elapsed_s'],proposal['horizon'],
                           proposal['gain_s'],proposal['timed_s'])
        save(args.replay/'amortization.csv',rows)
        for row in rows:
            print(row)


if __name__ == '__main__':
    main()
