"""CPU checks of prior-only allocation, sparse schedules and frozen request policy."""
from copy import deepcopy
from itertools import combinations
import unittest
from unittest.mock import patch

import e15_bench as bench
import e15_budget as budget
import e15_overlay as overlay
from e15_shapes import rows_for


class BudgetTest(unittest.TestCase):
    def test_no_allocation_below_break_even(self):
        counts = {39805:2,39815:1}
        for horizon, seconds in ((0,60),(30,60),(100,19)):
            self.assertEqual(budget.optimize(counts,3,horizon,seconds,1,15,5), ([],0,0))

    def test_group_setup_once_and_no_overrun(self):
        counts = {39805:4,39806:3,39851:5}
        # Two independent groups cost 50. A shared group costs 35.
        self.assertEqual(budget.optimize(counts,12,120,35,1,10,15), ([39805,39806],35,35))
        self.assertEqual(budget.optimize(counts,12,120,50,1,10,15), ([39805,39851],50,40))

    def test_choice_matches_exhaustive_budget(self):
        counts, total, _, _ = budget.priors()
        for horizon in (100,250,520):
            for limit in (0,60,105,220,300):
                chosen, cost, net = budget.optimize(counts,total,horizon,limit,1.2,22.,20.)
                self.assertLessEqual(cost,limit)
                rewards = []
                for k in range(len(counts)+1):
                    for group in combinations(counts,k):
                        expected = 22*k+20*len({rows_for(v) for v in group})
                        if expected<=limit:
                            rewards.append(horizon*1.2*sum(counts[v] for v in group)/total-expected)
                self.assertAlmostEqual(net,max(rewards),places=5)

    def test_holdouts_not_used(self):
        plan = budget.plan(520,300)
        self.assertEqual(plan['samples'],13)
        self.assertEqual(set(plan['inputs']),{'E12-ce-summary.csv','E12-summary.csv','E14-pairs.csv'})
        self.assertEqual(len(plan['lengths']),10)
        self.assertEqual(sum(plan['counts'].values()),12)
        self.assertAlmostEqual(plan['timed_s']*116,2101.21,places=2)
        self.assertEqual(bench.settings('sp-19904',plan)['splits'],[7])
        self.assertEqual(bench.settings('sp-19936',plan)['iters'],30)
        plan['lengths'].append(39829)
        with self.assertRaises(ValueError):
            budget.verify(plan)

    def test_partial_selection_is_bound_to_its_plan(self):
        key = 'c'*64
        plan = budget.plan(520,50)
        self.assertEqual(len(plan['lengths']),1)
        v = str(plan['lengths'][0])
        selection = dict(key=key,hashes={},grid=False,adaptive=plan,sp={v:7},
                         tp={'19936':dict(chunks=4,reuse=True,median_ms=36.,baseline_ms=55.)})
        with patch.object(bench,'dependencies',return_value={}):
            frozen = overlay.snapshot(selection,key)
            table, heads = overlay.tables({},dict(first=7,valid=[39777,39804],transport='ce'),frozen,key)
            self.assertIn('19936',table)
            self.assertEqual(len(heads),3)
            self.assertNotIn((19936,39829),heads)
            for bad in ({}, {v:6}, {v:8}, {v:7,'39829':7}):
                with self.assertRaises(ValueError):
                    overlay.snapshot(dict(selection,sp=bad),key)
            changed = deepcopy(selection)
            changed['adaptive']['counts'][v] += 1
            with self.assertRaises(ValueError):
                overlay.snapshot(changed,key)

    def test_invalid_budget_data(self):
        for counts in ({39829:1},{39805:-1},{39806:1.5},{39848:15}):
            with self.assertRaises(ValueError):
                budget.optimize(counts,13,520,300,1,1,1)
        with self.assertRaises(ValueError):
            budget.plan(520,-1)

    def test_reject_wrong_padded_shape_even_if_both_policies_fall_back(self):
        block = ''.join(
            f'E13_SP pid={i} rid=0123456789abcdef tokens=19936 valid=39806 first=14 transport=native\n'
            f'E13_PICK pid={i} rid=0123456789abcdef tokens=19936 chunks=1 reuse=0 hit=0\n'
            f'E13_END pid={i} rid=0123456789abcdef calls=200 status=ok\n' for i in range(4))
        with self.assertRaisesRegex(ValueError,'SP receipt'):
            overlay.route(block,range(4),{},{},False)
        self.assertEqual(overlay.route(block.replace('39806','39809'),range(4),{},{},False)[1]['sp_first'],14)
