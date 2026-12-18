"""CPU checks of the exact TP order, waits, schedule choices and paired audit."""
from contextlib import redirect_stderr
from copy import deepcopy
import io
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import qk_compare
import run
import test_qk_compare as fixtures
import tp_bench as bench
import tp_pipeline


class Tensor:
    shape = (19904,5376)
    device = 'cuda'
    dtype = 'bf16'
    is_cuda = True

    def __init__(self,tag):
        self.tag = tag

    def __len__(self):
        return self.shape[0]

    def is_contiguous(self):
        return True

    def chunk(self,n):
        return [Tensor(self.tag+str(i)) for i in range(n)]


class PipelineTests(unittest.TestCase):
    def simulate(self,mode,n):
        calls = []
        pg = object()

        def reduce(x,group,async_op=False):
            self.assertIs(pg,group)
            calls.append(x.tag)
            return SimpleNamespace(wait=lambda: calls.append('wait'+x.tag)) if async_op else None

        def compute(a,r,idx):
            i = a.tag[1:]
            self.assertEqual((r.tag,idx.tag),('r'+i,'t'+i))
            calls.append('M'+i)
            return Tensor('x'+i),Tensor('B'+i)

        def join(parts):
            tags = [x.tag for x in parts]
            prefix = tags[0][0]
            self.assertEqual(tags,[prefix+str(i) for i in range(n)])
            calls.append('join'+prefix)

        dist = SimpleNamespace(all_reduce=reduce,get_world_size=lambda _: 2)
        torch = SimpleNamespace(distributed=dist,bfloat16='bf16',cat=join)
        with patch.dict(sys.modules,{'torch':torch,'torch.distributed':dist}):
            tp_pipeline.pipeline(Tensor('A'),Tensor('r'),Tensor('t'),compute,pg,mode,n)
        return calls

    def test_consumers_wait_for_the_right_slices(self):
        self.assertEqual(self.simulate('native',1),['A','M','B'])
        self.assertEqual(self.simulate('dual',2),
                         ['A0','A1','waitA0','M0','B0','waitA1','M1','B1','joinx','waitB0','waitB1','joinB'])
        self.assertEqual(self.simulate('single',2),['A','M0','B0','M1','B1','joinx','waitB0','waitB1','joinB'])
        self.assertEqual(self.simulate('serial',2),['A0','A1','M0','B0','M1','B1','joinx','joinB'])
        self.assertEqual(self.simulate('serial_b',2),['A','M0','B0','M1','B1','joinx','joinB'])
        for args in [('native',2),('dual',3),('dual',1),('other',4)]:
            with self.assertRaises(ValueError):
                self.simulate(*args)

    def test_rotating_order(self):
        self.assertEqual(len(bench.VARIANTS),13)
        for i in range(0,26,2):
            self.assertEqual(bench.order(i),bench.order(i+1)[::-1])
        for name in bench.VARIANTS:
            self.assertEqual(sorted(bench.order(i).index(name) for i in range(26)),sorted(list(range(13))*2))

    def test_summary_requires_exact_values_and_overlap(self):
        rows = []
        for rank,gpu in enumerate(bench.DEVICES):
            trials = [dict(iteration=i+1,name=n,cuda_ms=(32 if n.startswith('dual') else 52)+rank,
                           peak_extra_mib=50) for i in range(2) for n in bench.order(i)]
            checks = [dict(rank=rank,name=n,stage=k,bits_differ=int(n=='dual2' and k=='b' and rank==3))
                      for n in bench.VARIANTS for k in bench.CHECKS]
            profiles = [dict(rank=rank,name=n,gemm_shared_ms=10 if n!='dual8' else 0) for n in bench.VARIANTS]
            rows.append(dict(rank=rank,gpu=gpu,trials=trials,checks=checks,profiles=profiles))
        data = bench.summarize(rows,2)
        self.assertEqual([v['name'] for v in data['summary'] if v['candidate']],['dual4'])
        self.assertEqual(data['summary'][0]['median_ms'],55)
        for key in ('trials','checks','profiles'):
            broken = deepcopy(rows)
            broken[2][key].pop()
            with self.assertRaises((ValueError,RuntimeError)):
                bench.summarize(broken,2)

    def test_tp_evidence_is_distinct(self):
        candidate = 'A-dual4'
        plan,cfg = fixtures.fixture()
        cfg[candidate] = cfg.pop(fixtures.TEST)
        cfg[candidate]['variant'] = candidate
        plan['variants'][0] = candidate
        for c in (plan,*cfg.values()):
            c.update(qk_study=False,tp_study='dual4')
        self.assertEqual(qk_compare.settings(plan,cfg,candidate),fixtures.ORDER)
        for flags in [dict(tp_study='single4'),dict(qk_study=True),dict(gpu_group='pair34')]:
            with patch.dict(cfg[candidate],flags),self.assertRaises(ValueError):
                qk_compare.settings(plan,cfg,candidate)
        log = fixtures.log(fixtures.TEST).replace('E6_QK','E78_TP')
        self.assertEqual(qk_compare.evidence(log,fixtures.WORKERS,candidate,candidate),1000)
        for wrong in (log.replace('200 tokens','100 tokens',1),log+'E6_QK',log.replace('19904','19903',1)):
            with self.assertRaises(ValueError):
                qk_compare.evidence(wrong,fixtures.WORKERS,candidate,candidate)

    def test_requires_explicit_gpu_group_and_replay(self):
        for flags in [[],['--gpu-group','numa0'],['--gpu-group','numa1','--replay','elsewhere'],
                      ['--gpu-group','pair34','--replay','elsewhere'],['--precision'],['--qk-study']]:
            with (patch.object(sys,'argv',['run','--tp-study','dual4',*flags]),
                  patch.object(run.os,'umask'),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit)):
                run.main()
        with self.assertRaisesRegex(ValueError,'invalid E7'):
            run.run(None,'A-dual4',[],False,False,group='numa0',tp_study='dual4',qk_study=True)


if __name__ == '__main__':
    unittest.main()
