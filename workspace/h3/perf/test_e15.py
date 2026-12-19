"""No GPU or model execution. Exercise worker payloads, acceptance gates and published CPU data."""
from concurrent.futures import CancelledError
import csv
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import e9_overlay
import e12_ce
import e13_overlay
import e15_bench as bench
import e15_ce
import e15_overlay as overlay
import e15_replay as replay
import e15_shapes as shapes
import tp_layer

KEY = '1'*64
TP = {'19904':dict(chunks=4, reuse=True, median_ms=36., baseline_ms=54.)}
SP = dict(first=7, transport='ce', valid=[39777,39804])
DOCS = Path(__file__).resolve().parents[3]/'docs/h3'


def sample(grid=False):
    sp = {str(v):7 for vv in shapes.MISSES.values() for v in vv}
    sp.update({'39805':6, '39815':8, '39855':14})
    if grid:
        sp.update({str(v):7 for n in shapes.ROWS for v in shapes.unobserved(n)})
    return dict(key=KEY, hashes=bench.dependencies(), grid=grid, sp=sp,
                tp={'19936':dict(chunks=2, reuse=False, median_ms=42., baseline_ms=53.)})


def read(name):
    with (DOCS/f'E15-{name}.csv').open() as f:
        return list(csv.DictReader(f))


class ShapeTest(unittest.TestCase):
    def test_grid_covers_exactly_two_padded_lengths(self):
        seen = list(shapes.ORIGINAL)
        for stage in (*bench.STAGES[1:], *bench.GRID):
            plan = bench.settings(stage)
            self.assertTrue(all(shapes.rows_for(v) == plan['shape'][1] for v in plan['valid']))
            self.assertEqual(plan['iters'] % (2*(1+len(plan['splits'])*2)), 0)
            seen.extend(plan['valid'])
        self.assertEqual(sorted(seen), list(range(39745,39873)))
        self.assertEqual(shapes.rows_for(39744),19872)
        self.assertEqual(shapes.rows_for(39873),19968)
        for value in (True, 0, 39808., 131073):
            with self.assertRaises(ValueError):
                shapes.rows_for(value)

    def test_private_build_restores_old_default_even_on_failure(self):
        original = tp_layer.build
        with self.assertRaisesRegex(RuntimeError,'abort'), shapes.full_layer(19936) as builder:
            self.assertIs(builder, tp_layer.build)
            self.assertEqual(tp_layer.TOKENS,19936)
            raise RuntimeError('abort')
        self.assertIs(original, tp_layer.build)
        self.assertEqual(tp_layer.TOKENS,19904)

    @unittest.skipUnless(find_spec('torch'), 'CPU torch unavailable')
    def test_truncated_prefix_rejected(self):
        import torch
        data = SimpleNamespace(meta={'tokens':19936})
        for n in (19904,19936):
            data.a = data.residual = torch.empty(n,5376,dtype=torch.bfloat16,device='meta')
            data.indices = torch.empty(n,dtype=torch.long,device='meta')
            if n == 19936:
                shapes.check_layer(data,19936)
            else:
                with self.assertRaises(ValueError):
                    shapes.check_layer(data,19936)

    @unittest.skipUnless(find_spec('torch'), 'CPU torch unavailable')
    def test_disjoint_bounded_views(self):
        import torch
        flat = torch.empty(e15_ce.CAPACITY, device='meta', dtype=torch.bfloat16)
        for n in shapes.ROWS:
            for h in shapes.SPLITS:
                a, b = e15_ce.views(flat,n,h)
                self.assertEqual(a.shape,(4,2,n,h,128))
                self.assertEqual(b.shape,(4,2,n,14-h,128))
                self.assertEqual(a.numel(),b.storage_offset())
                self.assertEqual(a.numel()+b.numel(),4*n*28*128)
        for buf, n, h in ((flat[:-1],19936,7),(flat,19968,7),(flat,19904,14),(flat,19904,7.0)):
            with self.assertRaises(ValueError):
                e15_ce.views(buf,n,h)

    def test_specialization_keeps_old_globals_and_common_streams(self):
        for n in (19936,19904,19936):
            impl = e15_ce.implementation(n)
            self.assertIs(impl, e15_ce.implementation(n))
            self.assertEqual(impl.__globals__['SHAPE'],shapes.shape(n))
            self.assertEqual(impl.__globals__['native'].__globals__['SHAPE'],shapes.shape(n))
            self.assertEqual(4*impl.__globals__['ELEMENTS'],e15_ce.CAPACITY)
            self.assertIs(impl.__globals__['STREAMS'],e12_ce.STREAMS)
            self.assertEqual(bench.sp_runner(n).__globals__['experiment'].__globals__['SIZE'],shapes.shape(n))
        self.assertEqual(e12_ce.SHAPE[1],19904)
        self.assertEqual(e12_ce.WORKSPACE_MIB,544.25)
        self.assertEqual(e15_ce.WORKSPACE_MIB,545.125)

    def test_workspace_metadata_is_set_in_the_worker(self):
        profile = bench.sp_runner(19936).__globals__['experiment'].__globals__['profile']
        timeline = profile.__globals__['timeline']
        with patch.object(bench.base,'timeline',side_effect=lambda *args:dict(workspace_mib=0.)):
            self.assertEqual(timeline([],0,39815,'serial_6','ce')['workspace_mib'],545.125)
            self.assertEqual(timeline([],0,39815,'overlap_8','ce')['workspace_mib'],545.125)
            self.assertEqual(timeline([],0,39815,'native','ce')['workspace_mib'],0.)

    def test_wrong_prefix_fails_before_cuda(self):
        with self.assertRaises(ValueError):
            e15_ce.attention(SimpleNamespace(shape=shapes.shape(19904)),None,None,None,39809,7,True)

    def test_head_selection_respects_failed_and_marginal_candidates(self):
        def pick(first, best, eligible=True):
            data = [dict(valid=39815, layer='all', name='overlap_7', candidate=eligible, median_ms=63.)]
            data.append(dict(data[0],name='overlap_6',median_ms=first,candidate=best))
            data.extend([dict(data[1],valid=39816,median_ms=1.),dict(data[1],layer=24,median_ms=2.)])
            return bench.choose(data,39815)
        self.assertEqual(pick(61.51,True),7)
        self.assertEqual(pick(61.5,True),6)
        self.assertEqual(pick(58.,False),7)
        self.assertEqual(pick(64.,True,False),6)
        self.assertEqual(pick(58.,False,False),14)


@unittest.skipUnless((e9_overlay.LIB/'vllm_omni').is_dir(), 'requires pinned local dependencies')
class JointPolicyTest(unittest.TestCase):
    def test_reject_stale_partial_and_ineligible_plans(self):
        plan = sample()
        for change in [dict(key='a'*64),dict(hashes={}),dict(grid=True),dict(grid=1),dict(sp={}),
                       dict(tp=TP),dict(sp={**plan['sp'],'39815':4}),dict(sp={**plan['sp'],'39815':7.0}),
                       dict(tp={'19936':dict(plan['tp']['19936'],median_ms=52.99)})]:
            with self.assertRaises(ValueError):
                overlay.snapshot({**plan,**change},KEY)
        all_rows = sample(True)
        all_rows['sp']['39812'] = 6
        with self.assertRaises(ValueError):
            overlay.snapshot(all_rows,KEY)

    def test_unknown_fallback_and_checksum(self):
        frozen = overlay.snapshot(sample(),KEY)
        tp, heads = overlay.tables(TP,SP,frozen,KEY)
        self.assertEqual(set(tp),{'19904','19936'})
        self.assertEqual(set(TP),{'19904'})
        self.assertEqual(heads[19936,39815],8)
        self.assertEqual(heads[19904,39805],6)
        for invalid in ((19904,39815),(19936,39855),(19936,39829),(19968,39904)):
            self.assertNotIn(invalid,heads)
        frozen['selection']['sp']['39815'] = 7
        with self.assertRaisesRegex(ValueError,'checksum'):
            overlay.tables(TP,SP,frozen,KEY)

    def test_receipts_reject_lost_worker_and_wrong_transport(self):
        plan = overlay.snapshot(sample(),KEY)
        tables = overlay.tables(TP,SP,plan,KEY)
        log = ''.join(f'E13_SP pid={p} rid=0123456789abcdef tokens=19936 valid=39815 first=8 transport=ce\n'
                      f'E13_PICK pid={p} rid=0123456789abcdef tokens=19936 chunks=2 reuse=0 hit=1\n'
                      f'E13_END pid={p} rid=0123456789abcdef calls=200 status=ok\n' for p in range(4))
        self.assertEqual(overlay.route(log,range(4),*tables,False)[1]['sp_first'],8)
        for old,new in [('pid=3','pid=2'),('ce\n','native\n'),('first=8','first=7'),
                        ('valid=39815','valid=39829'),('chunks=2','chunks=4'),('calls=200','calls=199')]:
            with self.assertRaises(ValueError):
                overlay.route(log.replace(old,new),range(4),*tables,False)

    def test_public_and_private_worker_payloads(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/'A-service'
            folder.mkdir()
            for filename, obj in [('policy.json',TP),('sp.json',SP),('../plan.json',dict(key=KEY))]:
                (folder/filename).write_text(json.dumps(obj))
            baseline = e9_overlay.files(folder)
            self.assertEqual(baseline,e13_overlay.files(folder))
            for grid in (False,True):
                extra = overlay.snapshot(sample(grid),KEY)
                (folder/'e15.json').write_text(json.dumps(extra))
                files = e9_overlay.files(folder)
                self.assertEqual(set(files)-set(baseline),{'e15_ce.py','e15_shapes.py'})
                self.assertEqual(files['e12_ce.py'],baseline['e12_ce.py'])
                self.run_payload(files,grid)
            (folder/'e15.json').unlink()
            self.assertEqual(e9_overlay.files(folder),baseline)

    def run_payload(self, files, grid):
        sp, tp = ModuleType('e13_sp'), ModuleType('e13_runtime')
        ce = MagicMock()
        with patch.dict(sys.modules,{'e13_sp':sp,'e13_runtime':tp,'e15_ce':ce}):
            for module in (tp,sp):
                src = files[module.__name__+'.py'].decode().replace(e9_overlay.RECEIPT,'')
                exec(src,vars(module))
            self.assertEqual(tp.TABLE[19936],(2,False))
            self.assertEqual(len(sp.HEADS),127 if grid else 11)
            vote = [1,2,19936,39815,8]
            self.assertEqual(sp.agree([vote]*4),8)
            self.assertEqual(sp.agree([vote]*3+[[*vote[:4],7]]),14)
            self.assertEqual(sp.agree([[1,2,19936,39816,8]]*4),14)
            with self.assertRaises(ValueError):
                sp.agree([vote]*3+[[1,2,19936,39816,8]])
            with self.assertRaises(TypeError):
                sp.HEADS[19936,39816] = 8
            tp._record, tp.run = MagicMock(), MagicMock()
            tp._decide = lambda rid,n,*args: (*tp.TABLE.get(n,(1,False)),n in tp.TABLE)
            sp._eligible_group = lambda layer,x,m,v,d: 1 if d and (x[0].shape[1],v) in sp.HEADS else None
            sp._vote = lambda rid,n,v,h,d: sp.agree([[1,2,n,v,h]]*4)
            request = SimpleNamespace(num_reqs=1, request_id='cancel')
            def clip(n,v,h,abort=False):
                q = MagicMock(shape=(n,28,128),device='cpu',dtype='bf16')
                q.__len__.return_value = n
                out = SimpleNamespace(shape=(1,n,28,128),device='cpu',dtype='bf16',squeeze=lambda _:q)
                ce.attention.return_value = q.unsqueeze.return_value = out
                with tp.request_scope(request):
                    tp.bind(dict(task='fl2va',num_outputs=1,num_steps=4),50)
                    for i in range(200):
                        layer = SimpleNamespace(_e13_sp_layer=i%50, _prefix=f'blocks.{i%50}.attn',
                                                attention=lambda *args:out, softmax_scale=128**-0.5)
                        sp.forward(layer,q,q,q,None,v,True)
                        tp.dispatch(i%50,q,None,None,None,None,None)
                        if abort:
                            raise CancelledError()
                    self.assertEqual(tp.current().sp.first,h)
                    self.assertEqual(tp.current().sp.calls,200)
            with self.assertRaises(CancelledError):
                clip(19936,39815,8,True)
            with self.assertRaises(RuntimeError):
                tp.current()
            for n,v,h in [(19904,39777,7),(19936,39815,8),(19904,39805,6),(19968,39904,14),
                          (19936,39829,7 if grid else 14),(19936,39855,14)]:
                request.request_id = f'shape-{n}-{v}'
                clip(n,v,h)
            self.assertEqual(ce.attention.call_count,801 if grid else 601)


class OfflineEvidenceTest(unittest.TestCase):
    def test_cpu_layers_full_rows_and_exact_bits(self):
        data = read('cpu')
        self.assertEqual(len(data),18)
        self.assertEqual({(int(x['layer']),int(x['sp']),int(x['chunks'])) for x in data},
                         {(l,s,h) for l in (0,24,49) for s in range(2) for h in (2,4,8)})
        for x in data:
            self.assertEqual(int(x['rows_per_chunk'])*int(x['chunks']),19936)
            self.assertEqual(int(x['elements']),19936*5376)
            self.assertEqual((x['device'],x['differing'],x['differing_rows']),('cpu','0','0'))

    def test_layout_coverage(self):
        data = read('layout')
        self.assertEqual(len(data),6)
        self.assertEqual({(int(x['rows']),int(x['first'])) for x in data},
                         {(n,h) for n in shapes.ROWS for h in shapes.SPLITS})
        for x in data:
            self.assertEqual(int(x['output_elements']),2*int(x['rows'])*28*128)
            self.assertEqual(float(x['capacity_mib']),e15_ce.WORKSPACE_MIB)
            self.assertEqual((x['device'],x['exact'],x['tail_intact']),('cpu','True','True'))

    def test_length_forecast_does_not_imply_policy(self):
        data = read('lengths')
        for case, expected in [('returning',(13,1,13,13)),('fresh',(12,1,3,12)),('long',(6,0,1,6)),
                               ('boundary',(2,0,0,0))]:
            group = [r for r in data if r['case']==case]
            self.assertEqual((len(group),*(sum(r[k+'_sp_length']=='True' for r in group)
                                           for k in ('e13','observed','grid'))),expected)
        for row in data:
            self.assertEqual(int(row['predicted_valid']),39734+int(row['prompt_tokens']))
            self.assertEqual(int(row['predicted_rows']),shapes.rows_for(int(row['predicted_valid'])))

    def test_replay_workload_separates_pairs(self):
        inputs = [(n,'frame.png',b'png','test',0) for n in ('warm1','aerial')]
        texts = [str(i) for i in range(33)]
        batches = {order:replay.workload(inputs,texts[:13],texts[13:25],texts[25:],order,len,39734)
                   for order in replay.ORDERS}
        jobs = [job for _,group in batches.values() for job in group]
        self.assertEqual(len(jobs),35)
        self.assertEqual(len({job[4] for job in jobs}),35)
        self.assertEqual({job[3] for job in jobs if job[0] != 'warm1'},set(texts))
        self.assertEqual(len(replay.predictions(batches)),33)

    def test_summary_keeps_all_fallbacks_and_excludes_warmup(self):
        def row(case, base, test, warm=False):
            pair = dict(case=case, warmup=warm, exact=True, predicted_valid=39815, e15_sp_valid=39815)
            for v, ms in [('e13',base), ('e15',test)]:
                pair.update({v+'_'+k:ms for k in ('api_s','stage_s','gpu_wh','peak_mib')})
                pair[v+'_chunks'] = 1
                pair[v+'_sp_transport'] = 'native'
            return pair
        pairs = [row('standard',1.,1000.,True), row('returning',3.,2.), row('fresh',4.,3.),
                 row('long',5.,2.), row('boundary',8.,9.)]
        stats = replay.summary(pairs)
        self.assertEqual(stats[-1]['pairs'],4)
        self.assertEqual(stats[-1]['e15_both'],0)
        self.assertAlmostEqual(stats[-1]['api_s_saved_pct'],20.)
        self.assertAlmostEqual(stats[-2]['api_s_saved_pct'],-12.5)
        self.assertEqual(stats[-1]['e15_peak_mib'],9.)
