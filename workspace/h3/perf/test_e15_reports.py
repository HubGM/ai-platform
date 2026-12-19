"""Read-only checks of the public E15 tables. Run with python3 -I -B."""
from collections import Counter, defaultdict
import csv
from itertools import product
import math
from pathlib import Path
from statistics import mean, median
import sys
import unittest
from xml.etree import ElementTree

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import e15_budget
import e15_figure


DOCS = Path(__file__).resolve().parents[3] / 'docs' / 'h3'
LAYERS = ('0', '24', '49')
VARIANTS = ('native', 'e13', 'e15')
CASES = dict(returning=13, fresh=12, long=6, boundary=2)


def read(name):
    with (DOCS/f'E15-{name}.csv').open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def groups():
    hot = [r for r in read('pairs') if r['warmup']=='False']
    return dict(all=hot, new=[r for r in hot if r['case']!='returning'],
                **{case:[r for r in hot if r['case']==case] for case in CASES})


class E15Published(unittest.TestCase):
    def index(self, name, fields, expected):
        rows = read(name)
        table = {tuple(r[k] for k in fields):r for r in rows}
        self.assertEqual(len(table),len(rows),name)
        self.assertEqual(set(table),set(expected),name)
        return table

    def test_tp_options(self):
        baseline = ('1','False')
        good = [baseline, ('4','False'), ('4','True')]
        bad = list(product(('2','8'),('False','True')))
        table = self.index('tp', ('chunks','reuse'), good+bad)
        trials = self.index('tp-trials', ('chunks','reuse','layer','iteration'),
                            ((*opt,l,str(i)) for opt,l,i in product(good,LAYERS,range(14))))
        times = defaultdict(list)
        for (c,reuse,l,_), t in trials.items():
            self.assertEqual(t['tokens'],'19936')
            times[c,reuse,l].append(float(t['slowest_ms']))
        for opt,r in table.items():
            self.assertEqual((r['tokens'],r['exact']),('19936',str(opt in good)))
            if opt in bad:
                self.assertGreater(int(r['differing']),0)
                self.assertEqual((r['first'],r['median_ms']),('fc1_shrink0',''))
                continue
            self.assertEqual((r['first'],r['differing']),('none','0'))
            rows = [t for key,t in trials.items() if key[:2]==opt]
            for col,fn,src in [('median_ms',median,'slowest_ms'),('peak_mib',max,'peak_mib'),
                               ('allocated_mib',median,'allocated_mib')]:
                self.assertAlmostEqual(float(r[col]),fn(float(t[src]) for t in rows))
        winner = min(good,key=lambda opt:float(table[opt]['median_ms']))
        self.assertEqual(winner,('4','True'))
        self.assertLessEqual(float(table[winner]['median_ms']),.99*float(table[baseline]['median_ms']))
        for l in LAYERS:
            self.assertLess(median(times[winner+(l,)]),median(times[baseline+(l,)]))

    def test_sp_timings_precision_and_traces(self):
        values = list(map(str,e15_budget.plan(520,300)['lengths']))
        modes = ('native','serial_7','overlap_7')
        ranks = ('0','1','2','3')
        checks = self.index('sp-checks', ('valid','layer','name','rank','phase'),
                            product(values,LAYERS,modes,ranks,('before','after')))
        for r in checks.values():
            self.assertEqual((r['finite'],r['differing']),('True','0'))
        profiles = self.index('sp-profiles', ('valid','name','rank'), product(values,modes,ranks))
        for (_,name,_),r in profiles.items():
            self.assertEqual(int(r['copy_events']),0 if name=='native' else 8)
            self.assertEqual(float(r['shared_ms'])>0,name=='overlap_7')
        trials = self.index('sp-trials', ('valid','layer','name','step'),
                            product(values,LAYERS,modes,map(str,range(30))))
        times = defaultdict(list)
        for (v,l,name,_),t in trials.items():
            for layer in (l,'all'):
                times[v,layer,name].append(float(t['slowest_ms']))
        summary = self.index('sp', ('valid','layer','name'), times)
        for (v,l,name),r in summary.items():
            ms = median(times[v,l,name])
            self.assertAlmostEqual(float(r['median_ms']),ms)
            self.assertAlmostEqual(float(r['native_saved_ms']),median(times[v,l,'native'])-ms)
            shared = min(float(profiles[v,name,rank]['shared_ms']) for rank in ranks)
            self.assertAlmostEqual(float(r['trace_min_shared_ms']),shared)
            self.assertEqual(r['candidate'],str(name=='overlap_7'))
            if name=='overlap_7':
                self.assertAlmostEqual(float(r['serial_saved_ms']),median(times[v,l,'serial_7'])-ms)
                self.assertGreaterEqual(float(r['native_saved_ms']),3.21)
                self.assertGreater(float(r['serial_saved_ms']),0)

    def test_planning_and_calibration_cost(self):
        plans = read('planning')
        self.assertEqual([int(r['horizon']) for r in plans],[20,100,200,240,260,520,2000])
        for r in plans:
            self.assertEqual(int(r['budget_s']),300)
            p = e15_budget.plan(int(r['horizon']),300)
            self.assertEqual(int(r['selected']),len(p['lengths']))
            self.assertEqual(r['selected_valid'],'|'.join(map(str,p['lengths'])))
            for k in ('predicted_cost_s','predicted_net_s'):
                self.assertAlmostEqual(float(r[k]),p[k])
        stages = read('calibration')
        self.assertEqual([(s['stage'],int(s['sp_lengths'])) for s in stages],
                         [('tp',0),('sp-19904',2),('sp-19936',8),('total',10)])
        for s in stages:
            elapsed = float(s['elapsed_s'])
            self.assertTrue(0<float(s['workers_s'])<=elapsed<math.inf)
            self.assertAlmostEqual(float(s['four_gpu_hours']),elapsed*4/3600)
        self.assertAlmostEqual(float(stages[-1]['workers_s']),sum(float(s['workers_s']) for s in stages[:-1]))
        self.assertGreaterEqual(float(stages[-1]['elapsed_s']),sum(float(s['elapsed_s']) for s in stages[:-1]))

    def test_launches_media_and_routes(self):
        pairs, starts = read('pairs'), read('starts')
        self.assertEqual(len(pairs),35)
        self.assertEqual(len({(p['order'],p['name']) for p in pairs}),35)
        self.assertEqual([(r['order'],r['variant']) for r in starts],
                         [('forward',v) for v in VARIANTS]+[('reverse',v) for v in reversed(VARIANTS)])
        warm = [p for p in pairs if p['warmup']=='True']
        self.assertEqual([(p['order'],p['name']) for p in warm],[('forward','warm1'),('reverse','warm1')])
        for r in starts:
            p, = [p for p in warm if p['order']==r['order']]
            self.assertGreater(float(r['ready_s']),0)
            self.assertAlmostEqual(float(r['first_api_s']),float(p[r['variant']+'_api_s']))
        hot = groups()['all']
        self.assertEqual(len({r['name'] for r in hot}),33)
        self.assertEqual(Counter(r['case'] for r in hot),CASES)
        for p,s in zip(hot,read('lengths'),strict=True):
            for k in ('case','order','predicted_valid'):
                self.assertEqual(p[k],s[k])
            self.assertEqual(int(p['predicted_valid']),39734+int(s['prompt_tokens']))
        added = {r['valid'] for r in read('sp') if r['candidate']=='True'}
        for p in pairs:
            self.assertEqual(p['exact'],'True')
            for v in VARIANTS:
                for m in ('api_s','stage_s','gpu_wh','peak_mib'):
                    self.assertTrue(0<float(p[v+'_'+m])<math.inf)
            valid = p['predicted_valid']
            rows = (int(valid)+63)//64*32
            for v in ('e13','e15'):
                prefix = v+'_vs_native_'
                for check in ('file_equal','video_equal','audio_equal'):
                    self.assertEqual(p[prefix+check],'True')
                self.assertEqual((int(p[prefix+'ssim_frames']),float(p[prefix+'ssim_min'])),(124,1))
                self.assertEqual((int(p[v+'_calls']),p[v+'_sp_valid'],int(p[v+'_tokens_per_rank'])),
                                 (200,valid,rows))
                tp = rows==19904 or (v=='e15' and rows==19936)
                sp = valid in ('39777','39804') or (v=='e15' and valid in added)
                self.assertEqual((int(p[v+'_chunks']),p[v+'_reuse'],p[v+'_hit']),
                                 (4 if tp else 1,str(tp),str(tp)))
                self.assertEqual((int(p[v+'_sp_first']),p[v+'_sp_transport']),
                                 (7,'ce') if sp else (14,'native'))

    def test_summary(self):
        batches = groups()
        summary = self.index('summary', ('case',), product(batches))
        for case,rows in batches.items():
            r = summary[case,]
            self.assertEqual((int(r['pairs']),int(r['exact']),int(r['prediction_errors'])),
                             (len(rows),len(rows),0))
            for v in VARIANTS:
                self.assertEqual(float(r[v+'_peak_mib']),max(float(p[v+'_peak_mib']) for p in rows))
                if v!='native':
                    tp = {p['name'] for p in rows if int(p[v+'_chunks'])>1}
                    sp = {p['name'] for p in rows if p[v+'_sp_transport']=='ce'}
                    self.assertEqual([int(r[v+'_'+k]) for k in ('tp','sp','both')],[len(tp),len(sp),len(tp&sp)])
            for m in ('api_s','stage_s','gpu_wh'):
                avg = {v:mean(float(p[v+'_'+m]) for p in rows) for v in VARIANTS}
                for v in VARIANTS:
                    self.assertAlmostEqual(float(r[v+'_mean_'+m]),avg[v])
                    if v!='native':
                        self.assertAlmostEqual(float(r[v+'_vs_native_'+m+'_saved_pct']),100*(1-avg[v]/avg['native']))
                self.assertAlmostEqual(float(r[m+'_saved_pct']),100*(1-avg['e15']/avg['e13']))

    def test_amortization(self):
        g = groups()
        batches = {k:g[k] for k in ('all','new','returning')}
        batches['prior_double_fallback'] = [p for p in g['returning'] if p['e13_chunks']=='1' and
                                             p['e13_sp_transport']=='native']
        for order in ('forward','reverse'):
            batches[order] = [p for p in g['all'] if p['order']==order]
        costs = self.index('amortization', ('group',), product(batches))
        calibration = float(read('calibration')[-1]['elapsed_s'])
        plan = e15_budget.plan(520,300)
        for name,rows in batches.items():
            r = costs[name,]
            self.assertEqual((int(r['n']),int(r['horizon'])),(len(rows),520))
            self.assertAlmostEqual(float(r['calibration_s']),calibration)
            for v in VARIANTS:
                self.assertAlmostEqual(float(r[v+'_s']),mean(float(p[v+'_api_s']) for p in rows))
            self.assertAlmostEqual(float(r['saved_vs_native_pct']),100*(1-float(r['e15_s'])/float(r['native_s'])))
            gain = [float(p['e13_api_s'])-float(p['e15_api_s']) for p in rows]
            self.assertAlmostEqual(float(r['mean_increment_s']),mean(gain))
            self.assertAlmostEqual(float(r['median_increment_s']),median(gain))
            self.assertAlmostEqual(float(r['projected_net_s']),520*mean(gain)-calibration)
            self.assertEqual(r['break_even_requests'],str(math.ceil(calibration/mean(gain))) if mean(gain)>0 else '')
            for v in ('native','e13'):
                wins = sum(float(p[v+'_api_s'])>float(p['e15_api_s']) for p in rows)
                self.assertEqual(int(r['wins_vs_'+v]),wins)
            for v,col in [('e13','fixed_sp'),('e15','adaptive_sp')]:
                self.assertEqual(int(r[col]),sum(p[v+'_sp_transport']=='ce' for p in rows))
            extra = sum(p['e15_sp_transport']=='native' and int(p['e15_tokens_per_rank']) in (19904,19936)
                        for p in rows)
            self.assertEqual(int(r['possible_extra_grid_hits']),extra)
            expected = math.ceil(plan['timed_s']*116*len(rows)/(extra*plan['gain_s'])) if extra else ''
            self.assertEqual(r['estimated_grid_break_even'],str(expected))
            extra_cost = plan['timed_s']*116
            self.assertAlmostEqual(float(r['estimated_extra_grid_cost_s']),extra_cost)
            self.assertAlmostEqual(float(r['estimated_extra_grid_net_s']),
                                   520*plan['gain_s']*extra/len(rows)-extra_cost)

    def test_unseen_sensitivity(self):
        rows = groups()['new']
        def savings(batch):
            return 100*(1 - sum(float(r['e15_api_s']) for r in batch) /
                        sum(float(r['native_api_s']) for r in batch))
        per_order = [savings([r for r in rows if r['order']==k]) for k in ('forward','reverse')]
        self.assertEqual([round(x,2) for x in per_order], [8.30,7.87])
        leave_one_out = [savings(rows[:i]+rows[i+1:]) for i in range(len(rows))]
        self.assertEqual([round(f(leave_one_out),2) for f in (min,max)], [7.89,8.53])
        for changed,n,wins,net in [(True,8,8,22.9604),(False,12,2,-1.3245)]:
            delta = [float(r['e13_api_s'])-float(r['e15_api_s']) for r in rows
                     if (e15_figure.route(r,'e13') != e15_figure.route(r,'e15')) == changed]
            self.assertEqual((len(delta),sum(x>0 for x in delta)),(n,wins))
            self.assertAlmostEqual(sum(delta),net)

    def test_route_figure(self):
        pairs = read('pairs')
        svg = e15_figure.render(pairs)
        self.assertEqual((DOCS/'E15-latency.svg').read_text(),svg+'\n')
        root = ElementTree.fromstring(svg)
        counts = [sorted(len(batch) for _,batch in paths)
                  for _,_,paths in e15_figure.cohorts(pairs)]
        self.assertEqual(counts,[[1,1,2,2,5,9],[1,3,9]])
        self.assertEqual(len(root.findall('.//{*}circle')),27)
        with self.assertRaises(ValueError):
            e15_figure.render(pairs[:-1])


if __name__=='__main__':
    unittest.main()
