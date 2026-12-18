"""Offline E9 plan, receipt and matched analysis invariants."""
from collections import Counter
import unittest

from e9_compare import MODES, SHAPES, VARIANTS, compare, plan, receipts, table


class E9Tests(unittest.TestCase):
    def test_schedule(self):
        rows = [s for v in VARIANTS for s in plan(v)]
        self.assertEqual(len(rows), 42)
        base = {(r['case'], r['shot']) for r in rows if r['mode'] == 'default'}
        for v in VARIANTS:
            schedule = plan(v)
            self.assertEqual(len(schedule), len({s['name'] for s in schedule}))
            for i, spec in enumerate(schedule):
                self.assertIn((spec['case'], spec['shot']), base)
                self.assertEqual(spec['warmup'], spec['name'].startswith('warm'))
                if not spec['warmup']:
                    self.assertTrue(any(x['mode'] == spec['mode'] and x['case'] == spec['case']
                                        and x['warmup'] for x in schedule[:i]))
        counts = Counter(r['mode'] for r in rows if not r['warmup'] and r['case'] == 'standard')
        self.assertEqual(counts, {m: 3 for m in MODES})
        for case in ('small', 'short'):
            self.assertEqual(sum(r['case'] == case and not r['warmup'] for r in rows), 4)

    def test_receipt_integrity(self):
        pids = [7, 9, 1, 3]
        valid = ''.join(f'E9_TP pid={p} calls=400 tokens=8992 mode=dual4' for p in pids)
        self.assertEqual(receipts(valid, pids, 'dual4', 2), 8992)
        self.assertIsNone(receipts('', pids, 'default', 1))
        for changed in (valid.replace('pid=7', 'pid=9'), valid.replace('400', '200', 1),
                        valid.replace('8992', '9024', 1), valid.replace('dual4', 'torch', 1),
                        valid+'E9_TP', valid[:-1]):
            with self.assertRaises(ValueError):
                receipts(changed, pids, 'dual4', 2)
        with self.assertRaises(ValueError):
            receipts(valid, pids, 'default', 2)

    def test_matched_totals(self):
        rows = [s for v in VARIANTS for s in plan(v)]
        for r in rows:
            baseline = {'bowl': 20, 'aerial': 10, 'keeper': 30}.get(r['shot'], 999)
            delta = 0 if r['mode'] == 'default' else 3
            r.update(api_s=baseline-delta, stage_s=baseline-delta-1, gpu_wh=10, file_equal=True, video_equal=True, audio_equal=True)
        result = compare(rows)
        self.assertEqual(len(result), 15)
        self.assertEqual(len(table(result).splitlines()), 16)
        self.assertEqual({p['case'] for p in result}, set(SHAPES))
        pair, = [p for p in result if p['base'] == 'default' and p['test'] == 'dual4'
                 and p['case'] == 'standard']
        self.assertEqual((pair['api_s_saved_pct'], pair['api_wins'], pair['n']), (15, 3, 3))
        self.assertEqual(pair['gpu_wh_saved'], 0)
        self.assertTrue(pair['all_exact_vs_native'])
        next(r for r in rows if r['mode']=='dual4' and r['warmup'])['audio_equal'] = False
        result = compare(rows)
        self.assertTrue(any(not p['all_exact_vs_native'] for p in result))
        self.assertEqual(next(p for p in result if p['test']=='dual4')['api_s_saved_pct'], 15)
