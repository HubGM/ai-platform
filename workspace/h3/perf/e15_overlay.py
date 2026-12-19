"""E15 opt-in joint policy for an isolated replay. E11 and E13 snapshots remain read-only."""
import json
from pathlib import Path

import e11_cache
import e13_overlay
import e13_sp
import e15_bench
import e15_budget
from e15_shapes import MISSES, NEW, SPLITS, rows_for, unobserved
from report import ensure
from tp_overlay import RECEIPT

HERE = Path(__file__).resolve().parent


def snapshot(selection, key):
    """Check the calibration contract before freezing it into a service process."""
    fields = {'tp', 'sp', 'hashes', 'key', 'grid'}
    if 'adaptive' in selection:
        fields.add('adaptive')
    ensure(set(selection) == fields and type(selection['grid']) is bool
           and selection['key'] == key and selection['hashes'] == e15_bench.dependencies(), 'stale or incompatible calibration')
    tp, sp = selection['tp'], selection['sp']
    measured = {str(v) for vv in MISSES.values() for v in vv}
    grid = {str(v) for n in MISSES for v in unobserved(n)} if selection['grid'] else set()
    if 'adaptive' in selection:
        ensure(not selection['grid'], 'conflicting calibration modes')
        measured = set()
        grid = {str(v) for v in e15_budget.verify(selection['adaptive'])}
    ensure(set(tp) == {str(NEW)} and set(sp) == measured | grid and all(sp[v] in (7,14) for v in grid),
           'incomplete E15 calibration')
    entry = tp[str(NEW)]
    e11_cache._document(key, {NEW:entry})
    ensure((entry['chunks'] == 1 and entry['median_ms'] == entry['baseline_ms'])
           or (entry['chunks'] > 1 and entry['median_ms'] <= .99*entry['baseline_ms']),
           'unqualified E15 TP policy')
    ensure(all(type(h) is int and h in (*SPLITS, 14) for h in sp.values()), 'invalid SP policy')
    return dict(selection=selection, checksum=e11_cache._digest(selection))


def tables(policy, base, extra, key):
    """Exact per-rank TP lookup, exact (rows, valid) SP lookup. No extrapolation."""
    ensure(e13_sp.policy_first(base) == 7 and str(NEW) not in policy, 'unexpected E13 baseline')
    heads = {(19904,v):7 for v in e13_sp.VALID}
    if extra is None:
        return policy, heads
    selection = extra['selection']
    ensure(extra == snapshot(selection, key), 'joint policy checksum mismatch')
    heads.update({(rows_for(int(v)), int(v)):h for v,h in selection['sp'].items() if h != 14})
    return {**policy, **selection['tp']}, heads


def rewrite(code, replacements):
    for old, new in replacements:
        ensure(code.count(old) == 1, 'unexpected E13 worker source '+old)
        code = code.replace(old, new)
    return code


def files(folder):
    """Extend only the hash-checked E13 private payload. Keep cancellation and all-rank votes."""
    def read(name):
        return json.loads((folder/name).read_bytes(), object_pairs_hook=e13_overlay._unique)

    payload = e13_overlay.files(folder)
    policy, heads = tables(read('policy.json'), read('sp.json'), read('e15.json'),
                           read('../plan.json')['key'])
    row = policy[str(NEW)]
    payload['e13_runtime.py'] += (
        f"\nTABLE = MappingProxyType({{**TABLE, {NEW}: ({row['chunks']}, {row['reuse']})}})\n").encode()
    payload['minimax_h3_blocks.py'] = rewrite(payload['minimax_h3_blocks.py'].decode(), [
        ('packed_total == 39808 and used_q == used_kv',
         'packed_total == 2*q.shape[0] and used_q == used_kv'),
    ]).encode()
    sp = rewrite(payload['e13_sp.py'].decode(), [
        ('n != 19904 or valid not in VALID', 'HEADS.get((n, valid), NATIVE) != first'),
        ('valid not in VALID or tensors[0].shape[1] != 19904',
         '(tensors[0].shape[1], valid) not in HEADS'),
        ('x.shape != (1,19904,28,128)', 'x.shape != (1,q.shape[1],28,128)'),
        ('FIRST if group is not None else NATIVE', 'HEADS[n, valid] if group is not None else NATIVE'),
        ('decision.first != FIRST', 'decision.first != HEADS.get((n, valid))'),
        ('out = e12_ce.attention(', 'out = e15_ce.attention('),
    ])
    sp += ('\nfrom types import MappingProxyType\nimport e15_ce\n'
           f'SPLITS = {SPLITS!r}\nHEADS = MappingProxyType({dict(sorted(heads.items()))!r})\n')
    payload['e13_sp.py'] = sp.encode()
    for name in ('e15_ce.py', 'e15_shapes.py'):
        payload[name] = (HERE/name).read_bytes() + RECEIPT.encode()
    for name, data in payload.items():
        compile(data, name, 'exec')
    return payload


def route(block, pids, table, heads, standard):
    pick = e13_overlay.receipts(block, pids)
    n = pick['tokens_per_rank']
    row = table.get(str(n), dict(chunks=1, reuse=False))
    ensure(pick['hit'] == (str(n) in table) and pick['chunks'] == row['chunks']
           and pick['reuse'] == row['reuse'], 'unexpected TP result')
    matches = e13_sp.MARKER.findall(block)
    ensure(block.count('E13_SP') == len(matches) == 4 and {int(x[0]) for x in matches} == set(pids)
           and len({x[1:] for x in matches}) == 1, 'inconsistent SP receipts')
    _, rid, tokens, valid, first, transport = matches[0]
    v, h = int(valid), int(first)
    ensure(rid == pick['rid'] and int(tokens) == n and rows_for(v) == n
           and h == heads.get((n,v), 14) and transport == ('native' if h == 14 else 'ce'),
           'SP receipt disagrees with snapshot')
    ensure(not standard or (pick['chunks'] == 4 and h == 7), 'standard request regressed')
    pick.pop('rid')
    return rid, dict(**pick, sp_valid=v, sp_first=h, sp_transport=transport)
