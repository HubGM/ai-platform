"""E14.1 plan integrity, stock baseline isolation and paired statistics. No GPU."""
import unittest
from unittest.mock import patch

import e14_analyze as audit
from e14_run import BASE, TEST, ORDERS, SHOTS, workload

FIXTURES = [(name, name+'.png', name.encode(), name, i+1)
            for i,name in enumerate(('warm1','warm2',*SHOTS))]
TEXT = ['example '+str(i) for i in range(13)]


class PairTests(unittest.TestCase):
    def test_orders_and_holdouts(self):
        self.assertEqual([v for order in ORDERS.values() for v in order], [BASE,TEST,TEST,BASE])
        batches, held = [], []
        for order in ORDERS:
            specs, jobs = workload(FIXTURES, TEXT, order)
            self.assertEqual([r['name'] for r in specs], [j[0] for j in jobs])
            self.assertEqual([r['warmup'] for r in specs], [True]+[False]*(len(jobs)-1))
            self.assertEqual(len(jobs),len({r['name'] for r in specs}))
            batches.append([s for s in specs if not s['warmup'] and s['case']=='standard'])
            held.extend(j[3] for s,j in zip(specs,jobs) if s['case']=='heldout')
        self.assertCountEqual(held,TEXT)
        a,b = batches
        self.assertEqual(len(a),6)
        self.assertEqual([r['name'] for r in a], [r['name'] for r in reversed(b)])
        for shot in SHOTS:
            self.assertEqual(len({r['seed'] for r in a+b if r['shot']==shot}),4)

    def test_reject_invalid_cohort(self):
        for prompts in [TEXT[:-1],TEXT[1:]+['bowl'],TEXT[1:]+[' '],TEXT[1:]+[TEXT[-1]]]:
            with self.assertRaises(ValueError):
                workload(FIXTURES,prompts,'forward')

    def test_no_replay_schedule(self):
        with patch.object(audit.e9, 'settings') as check:
            cfg = dict(start_epoch=1,ready_epoch=4,ready_s=3)
            audit.check_settings(cfg,BASE)
            check.assert_called_once()
            with self.assertRaises(ValueError):
                audit.check_settings(dict(cfg,e9=[]),BASE)

    def test_sum_of_pairs_keeps_native_fallback(self):
        def pair(base,test,case,order='forward',warm=False):
            row = dict(case=case,order=order,warmup=warm,exact=True,
                       chunks=4 if case=='standard' else 1,sp_transport='ce' if case=='standard' else 'native')
            for k in ('api_s','stage_s','gpu_seconds','gpu_wh','peak_mib','max_c'):
                row[k+'_base'],row[k+'_test'] = base,test
            return row
        pairs = [pair(1000,1,'standard',warm=True),pair(40,35,'standard'),pair(10,11,'heldout','reverse')]
        counts = {(r['order'],r['group']):r for r in audit.summarize(pairs)}
        mixed = counts['both','all']
        self.assertEqual((mixed['n'],mixed['api_s_wins'],mixed['api_s_saved_pct']), (2,1,8))
        self.assertEqual(counts['both','heldout']['api_s_saved_pct'],-10)
        self.assertEqual(counts['forward','ce']['api_s_saved_pct'],12.5)
        with self.assertRaises(ValueError):
            audit.summarize([pair(10,float('nan'),'standard')])

    def test_worker_path_must_match_snapshot(self):
        pids=range(1,5)
        def marker(pid,n):
            return (f'E13_SP pid={pid} rid=0123456789abcdef tokens={n} valid=39815 first=14 transport=native\n'
                    f'E13_PICK pid={pid} rid=0123456789abcdef tokens={n} chunks=1 reuse=0 hit=0\n'
                    f'E13_END pid={pid} rid=0123456789abcdef calls=200 status=ok\n')
        block=''.join(marker(i,19936) for i in pids)
        sp=dict(first=7,transport='ce',valid=[39777,39804])
        _, route = audit.route(block,pids,{},sp,False)
        self.assertFalse(route['hit'])
        for invalid, table, standard in [(block,{},True),(block.replace('39815','39816',1),{},False),
                                        (block,{'19936':dict(chunks=2,reuse=True)},False)]:
            with self.assertRaises(ValueError):
                audit.route(invalid,pids,table,sp,standard)


if __name__ == '__main__':
    unittest.main()
