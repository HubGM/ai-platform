"""Synthetic checks for ranking, stale/incomplete evidence and the private replay adapter."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import e9_overlay
import e11_bench as bench
import e11_dispatch as dispatch
import e11_run as replay
import e11_tune as tune


def records():
    ranks = [[] for _ in range(4)]
    for rank, rows in enumerate(ranks):
        for layer in bench.LAYERS:
            for chunks, reuse in bench.OPTIONS:
                bad = chunks == 8
                t = {1:40, 2:36, 4:31, 8:20}[chunks] - int(reuse)
                trials = [] if bad else [dict(iteration=i, ms=t+rank, peak=200., allocated=500.)
                                         for i in range(4)]
                rows.append(dict(tokens=32, layer=layer, rank=rank, chunks=chunks, reuse=reuse,
                                 trials=trials, first='fc1_shrink0' if bad else 'none', differing=int(bad)))
    return ranks


class BenchTest(unittest.TestCase):
    def test_bit_gate_and_slowest_rank(self):
        data = records()
        selection, summary, trials = bench.summarize(data, [32], 4)
        self.assertEqual(selection, {32:dict(chunks=4, reuse=True, baseline_ms=43., median_ms=33.)})
        self.assertEqual(len(trials), 60)
        self.assertFalse(summary[-1]['exact'])
        for r in data[0]:
            if r['chunks'] == 4 and r['layer'] == 24:
                for t in r['trials']:
                    t['ms'] = 50.
        self.assertEqual(bench.summarize(data, [32], 4)[0][32]['chunks'], 2)
        for rows in data:
            for r in rows:
                if r['chunks'] != 1:
                    for t in r['trials']:
                        t['ms'] = 42.9
        self.assertEqual(bench.summarize(data, [32], 4)[0][32]['chunks'], 1)

    def test_no_partial_results(self):
        for name in ('missing', 'duplicate', 'rank', 'mismatch', 'nan', 'partial'):
            data = records()
            if name == 'missing':
                data[0].pop()
            elif name == 'duplicate':
                data[0].append(data[0][-1])
            elif name == 'rank':
                data[0][0]['rank'] = 3
            elif name == 'mismatch':
                data[2][1]['differing'] = 1
            elif name == 'nan':
                data[2][2]['trials'][0]['ms'] = float('nan')
            else:
                data[1][2]['trials'].pop()
            with self.subTest(name=name), self.assertRaises(ValueError):
                bench.summarize(data, [32], 4)

    def test_cache_hit_skips_launch(self):
        with patch.object(tune, 'identity', return_value=('1'*64,{},'','')), \
             patch.object(tune.e11_cache,'load',return_value={32:{'chunks':1}}), \
             patch.object(tune,'launch') as launch, patch('builtins.print'):
            tune.tune([32], False, [])
            launch.assert_not_called()

    def test_cache_choice_and_consensus(self):
        table = {32:(4,True), 64:(2,False), 96:(1,False)}
        self.assertEqual(dispatch.choice(table,32,'tuned'),(4,1,1))
        self.assertEqual(dispatch.choice(table,64,'toggle'),(2,1,1))
        self.assertEqual(dispatch.choice(table,96,'toggle'),(1,0,1))
        self.assertEqual(dispatch.choice(table,128,'tuned'),(1,0,0))
        self.assertEqual(dispatch.agree([[32,4,1,1]]*4),(4,1,1))
        self.assertEqual(dispatch.agree([[32,4,1,1]]*3+[[32,4,0,1]]),(1,0,0))
        with self.assertRaises(ValueError):
            dispatch.agree([[32,4,1,1]]*3+[[64,4,1,1]])
        with self.assertRaises(ValueError):
            dispatch.agree([[32,1,1,1]]*4)

    def test_paired_plan(self):
        base, test = map(replay.plan, replay.VARIANTS)
        self.assertEqual((len(base),len(test)),(9,16))
        for row in base:
            matched = [t for t in test if all(t[k] == row[k] for k in row if k not in ('mode','name'))]
            self.assertEqual(sorted(r['mode'] for r in matched),
                             ['tuned'] if row['case']=='miss' else ['toggle','tuned'])

    @unittest.skipUnless(e9_overlay.LIB.is_dir(), 'requires pinned H3 source')
    def test_overlay_and_receipts(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'A-buffer'
            path.mkdir()
            (path/'schedule.json').write_text('["tuned","toggle"]')
            (path/'policy.json').write_text(json.dumps({32:dict(chunks=4,reuse=True,
                                                                 median_ms=33.,baseline_ms=43.)}))
            payload = e9_overlay.files(path)
            block = payload['minimax_h3_blocks.py'].decode()
            self.assertIn('return _e9_forward(self, h, residual, combined_indices', block)
            self.assertNotIn('return indexed_gate(residual, gate_mlp, h, combined_indices)', block)
            self.assertIn('TABLE = {32: (4, True)}',payload['e11_dispatch.py'].decode())
            overlay = path/'e9-overlay'
            overlay.mkdir()
            (path/'rank.json').write_text(json.dumps(dict(workers=[{'pid':p} for p in range(4)])))
            for name,data in payload.items():
                (overlay/name).write_bytes(data)
                for p in range(4):
                    (overlay/f'{Path(name).stem}.{p}.sha256').write_text(hashlib.sha256(data).hexdigest())
            self.assertEqual(len(e9_overlay.verify(path)),64)
            (overlay/'e11_pipeline.2.sha256').unlink()
            with self.assertRaises(ValueError):
                e9_overlay.verify(path)


class ReplayAuditTest(unittest.TestCase):
    def test_separate_fill_requires_same_key_and_exact_misses(self):
        import e11_audit
        hit = dict(hit=True, tokens_per_rank=19904)
        miss = dict(hit=False, tokens_per_rank=7840)
        with patch.object(e11_audit, 'calibration', return_value=('key', {7840:{}}, ['m'], ['t'])):
            result = e11_audit.check_fill(Path('fill'), 'key', [hit, miss, miss])
            self.assertEqual(result, {'miss':['m'], 'miss-trials':['t']})
            for key, rows in [('stale', [miss]), ('key', [hit]), ('key', [miss, dict(miss, tokens_per_rank=32)])]:
                with self.assertRaises(ValueError):
                    e11_audit.check_fill(Path('fill'), key, rows)

    def test_matched_independent_of_order(self):
        import e11_audit
        base = dict(case='medium', shot='bowl', warmup=False, hit=True, chunks=2, base_seq=3,
                    tokens_per_rank=12128, file_equal=True, video_equal=True, audio_equal=True,
                    stage_s_test=15., api_s_test=16., peak_mib_test=1234, gpu_wh_test=7.)
        cat = dict(base, reuse=False)
        reuse = dict(base, reuse=True, stage_s_test=14.9, api_s_test=16.2)
        rows = [dict(cat, warmup=True), reuse, cat, dict(cat, hit=False)]
        sample, = e11_audit.matched(rows)
        self.assertEqual((sample['stage_s_saved'], sample['api_s_saved']), (.1,-.2))
        self.assertTrue(sample['both_exact'])
        for incompatible in ([cat,cat], [cat], [cat,dict(reuse, chunks=4)]):
            with self.assertRaises(ValueError):
                e11_audit.matched(incompatible)

    def test_only_calibrate_confirmed_misses(self):
        import e11_compare
        items = [dict(hit=True, tokens_per_rank=19904), dict(hit=False, tokens_per_rank=7808),
                 dict(hit=False, tokens_per_rank=7808), dict(hit=False, tokens_per_rank=7840)]
        evidence = ({}, {'workers':[{'pid':p} for p in range(4)]}, ['']*len(items), 'hash')
        with patch.object(e11_compare,'plans',return_value=({'A-buffer':[{}]*len(items)}, {})), \
             patch.object(e11_compare,'provenance',return_value={'key':'same'}), \
             patch.object(tune,'identity',return_value=('same',{},'','')), \
             patch('e9_compare.launch',return_value=evidence), \
             patch.object(e11_compare,'decision',side_effect=items):
            self.assertEqual(tune.observed_misses(Path('replay')), [7808,7840])
