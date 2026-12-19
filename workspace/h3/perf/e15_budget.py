"""Select SP calibrations from prior traffic only. All costs are four-card elapsed seconds."""
from collections import Counter
import csv
from hashlib import sha256
from itertools import product
import math
from pathlib import Path
from statistics import mean

from e15_shapes import MISSES, ORIGINAL, ROWS, rows_for

DOCS = Path(__file__).resolve().parents[3]/'docs/h3'
INPUTS = ('E14-pairs.csv', 'E12-ce-summary.csv', 'E12-summary.csv')


def priors():
    def read(name):
        with (DOCS/name).open(encoding='utf8', newline='') as stream:
            return list(csv.DictReader(stream))
    samples = [r for r in read(INPUTS[0]) if r['case']=='heldout' and r['warmup']=='False']
    if len(samples)!=13 or len({r['name'] for r in samples})!=13:
        raise ValueError('expected independent E14 requests')
    missed = Counter()
    for r in samples:
        n, v = int(r['tokens_per_rank']), int(r['sp_valid'])
        if (r['exact']!='True' or rows_for(v)!=n or n not in ROWS
                or r['sp_transport']!=('ce' if v in ORIGINAL else 'native')):
            raise ValueError('unexpected E14 evidence')
        if v not in ORIGINAL:
            missed[v] += 1
    if set(missed) != {v for vv in MISSES.values() for v in vv}:
        raise ValueError('inconsistent E14 support')
    times = read(INPUTS[1])
    kernel_s = 0.
    for name in ('native','serial_7','overlap_7'):
        rows = [r for r in times if r['name']==name and r['layer']=='all']
        if sorted(int(r['valid']) for r in rows)!=list(ORIGINAL):
            raise ValueError('missing E12 reference')
        kernel_s += mean(float(r['median_ms']) for r in rows)*3*30/1000
    api, = [r for r in read(INPUTS[2]) if r['metric']=='api_s']
    gain = float(api['native'])-float(api['overlap'])
    if not 0 < gain < 60 or not 0 < kernel_s < 600:
        raise ValueError('invalid SP prior')
    return missed, len(samples), kernel_s, gain


def optimize(counts, total, horizon, budget_s, gain, per_length_s, setup_s):
    """At fixed group size the most frequent prefixes are optimal. Charge setup once per group."""
    if (any(type(n) is not int or n < 0 for n in (horizon, budget_s)) or not total
            or any(type(v) is not int or v not in MISSES.get(rows_for(v),()) or type(c) is not int or c<1
                   for v,c in counts.items()) or sum(counts.values()) > total
            or not all(math.isfinite(x) and x>0 for x in (gain,per_length_s,setup_s))):
        raise ValueError('invalid traffic or budget')
    groups = [sorted((v for v in counts if rows_for(v)==n), key=lambda v:(-counts[v],v)) for n in ROWS]
    best = (0.,0,())
    for sizes in product(*(range(len(g)+1) for g in groups)):
        values = tuple(v for g,k in zip(groups,sizes,strict=True) for v in g[:k])
        cost = sum(k>0 for k in sizes)*setup_s + len(values)*per_length_s
        if cost <= budget_s:
            saving = sum(counts[v] for v in values)*horizon*gain/total
            best = max(best, (saving-cost, -cost, values))
    return list(best[2]), round(-best[1],6), round(best[0],6)


def plan(horizon, budget_s):
    counts, total, timed_s, gain = priors()
    # Planning allowances for warmup / validation and process startup. Actual costs are logged.
    setup, variable = 20., 1.25*timed_s
    lengths, cost, net = optimize(counts,total,horizon,budget_s,gain,variable,setup)
    return dict(horizon=horizon, budget_s=budget_s, lengths=lengths,
                counts={str(v):counts[v] for v in sorted(counts)}, samples=total,
                timed_s=round(timed_s,6), gain_s=round(gain,6), per_length_s=round(variable,6),
                setup_s=setup, predicted_cost_s=cost, predicted_net_s=net,
                inputs={name:sha256((DOCS/name).read_bytes()).hexdigest() for name in INPUTS})


def verify(proposal):
    if proposal != plan(proposal['horizon'], proposal['budget_s']):
        raise ValueError('adaptive calibration does not match historical evidence')
    return proposal['lengths']
