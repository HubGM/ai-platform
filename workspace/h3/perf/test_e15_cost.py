"""No GPU. Verify costs apply once, never amortize on warm-up, include negative outcomes."""
import unittest

import e15_cost as cost


class CostTest(unittest.TestCase):
    def test_bounds(self):
        self.assertIsNone(cost.crossover(10,0))
        self.assertIsNone(cost.crossover(10,-1))
        self.assertEqual(cost.crossover(10,3),4)
        self.assertEqual(cost.crossover(10,2),5)
        with self.assertRaises(ValueError):
            cost.crossover(10,float('nan'))

    def test_incomplete_or_failed_cost(self):
        good = dict(status='ok', workers_s=6., elapsed_s=7.)
        ledger = dict(stages={'tp':good,'sp-19936':good}, total_s=15.)
        self.assertEqual(cost.cost_rows(ledger,[39815,39848])[-1]['four_gpu_hours'], 60/3600)
        for bad in (dict(ledger,total_s=13.), dict(ledger,total_s=float('inf')),
                    dict(ledger,stages={'tp':good}), dict(ledger,stages={'tp':dict(good,status='failed'),
                                                                       'sp-19936':good})):
            with self.assertRaises(ValueError):
                cost.cost_rows(bad,[39815,39848])

    def test_different_regimes(self):
        cases = {r['horizon']:r['selected'] for r in cost.planning(300)}
        self.assertEqual([cases[h] for h in (20,240,520)],[0,2,10])
        self.assertTrue(all(row['selected']==0 for row in cost.planning(0)))

    def test_slow_requests_and_incomplete_evidence(self):
        pairs = []
        for i,case in enumerate(['standard']*2+['returning']*13+['fresh']*12+['long']*6+['boundary']*2):
            v = {'standard':39777,'returning':39815,'fresh':39778,'long':39829,'boundary':39904}[case]
            pairs.append(dict(order='reverse' if i%2 else 'forward',name='warm1' if i<2 else str(i),exact='True',warmup=str(i<2),
                       native_api_s=35.,e13_api_s=1000. if i<2 else 32.,e15_api_s=34. if case=='boundary' else 30.,
                       case=case,e13_sp_transport='native',e15_sp_transport='native',e13_sp_valid=v,e15_sp_valid=v,
                       e13_tokens_per_rank=cost.rows_for(v),e15_tokens_per_rank=cost.rows_for(v)))
        def report(batch):
            return cost.results(batch,120,520,1.2,18.)
        row=report(pairs)[1]
        self.assertEqual(row['group'],'new')
        self.assertAlmostEqual(row['mean_increment_s'],1.6)
        self.assertEqual(row['break_even_requests'],75)
        self.assertEqual(row['wins_vs_e13'],18)
        self.assertEqual(row['possible_extra_grid_hits'],18)
        self.assertAlmostEqual(row['projected_net_s'],712.)
        self.assertAlmostEqual(row['estimated_extra_grid_net_s'],520*18/20*1.2-116*18)
        self.assertIsNone(report(pairs)[2]['estimated_grid_break_even'])
        for change in (dict(exact='False'),dict(e13_sp_valid=39600),dict(native_api_s=0),
                       dict(order='other'),dict(name='33'),dict(e15_sp_transport='invalid')):
            with self.assertRaises(ValueError):
                report(pairs[:-1]+[dict(pairs[-1],**change)])
        with self.assertRaises(ValueError):
            report(pairs[:-1])
        with self.assertRaises(ValueError):
            report([dict(pairs[0], order='reverse'), *pairs[1:]])
        for r in pairs:
            for key in ('e13_tokens_per_rank','e15_tokens_per_rank'):
                r[key] = str(r[key])
        self.assertEqual(report(pairs)[1],row)
