"""E7/E8 offline replay checks with tiny synthetic videos and no CUDA."""
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import qk_compare as study
import test_qk_compare as fixture
import tp_compare
import tp_diagnose


class RepeatTests(unittest.TestCase):
    def test_opposite_orders_and_stale_context(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            default, candidate = study.BASE, 'A-dual4'
            samples = {}
            for name in (default,candidate):
                (root/name).mkdir()
                samples[name] = fixture.clips(root/name,None)
                for v in samples[name].values():
                    v['stage0_ms'] = 34000 if name==default else 31000
            with patch.object(study.single.quality,'compare'):
                paired = study.single.pair(root,samples[default],samples[candidate])
            for pair in paired:
                pair.update(stage0_ms_base=34000,stage0_ms_test=31000,stage0_ms_saved=3000,
                            outside_stage0_ms_saved=-3020)
            data = dict(base=default,test=candidate,order=fixture.ORDER,override={},paired=paired,
                        samples=samples,file_equal=dict.fromkeys(study.SHOTS,True),
                        launch_order=[candidate,default])
            a = dict(start=0,end=1,report=data,context=dict(sources=['a','b']))
            b = deepcopy(a)
            b.update(start=2,end=3)
            other = b['report']
            other['launch_order'].reverse()
            for batch in other['samples'].values():
                for shot,row in batch.items():
                    row['job'] += '-repeat'
                    if shot in study.SCENES:
                        row['seq'] = 8-row['seq']
            for pair in other['paired']:
                for key in ('base_seq','test_seq'):
                    pair[key] = 8-pair[key]
            report = tp_compare.combine(a,b)
            self.assertEqual(report['totals']['stage0_ms']['saved'],18000)
            self.assertTrue(report['all_mp4_equal'])
            self.assertEqual(len(report['paired']),6)
            self.assertNotIn('private-',study.repeat.public_csv(report['paired']))
            with patch.dict(b['context'],sources=['a','c']),self.assertRaises(ValueError):
                tp_compare.combine(a,b)
            with patch.dict(other,launch_order=data['launch_order']),self.assertRaises(ValueError):
                tp_compare.combine(a,b)

    def test_invalid_shape_before_initialization(self):
        with self.assertRaises(ValueError):
            tp_diagnose.locate(None,type('Fake',(),dict(a=range(31)))())


    @unittest.skipUnless(find_spec('torch'), 'CPU tensors required')
    def test_localize_first_difference_and_propagation(self):
        import torch
        def steps(torch,data,rows):
            n = len(data.a[rows])
            h = torch.zeros((n,8),dtype=torch.bfloat16)
            yield 'skip',h
            if n==8:
                h[0,0] = -0.0
            yield 'fc1_base',h
            yield 'act',h+float(n==8)

        with patch.object(tp_diagnose,'_steps',side_effect=steps):
            rows = tp_diagnose.locate(torch,type('Layer',(),dict(a=range(32)))())
        first, = [r for r in rows if r['first_difference']]
        self.assertEqual((first['stage'],first['chunks'],first['bits_differ']),('fc1_base',4,4))
        self.assertEqual(first['max_abs'],0.)
        self.assertEqual([r['max_abs'] for r in rows if r['stage']=='act'],[0.,1.,0.])

if __name__ == '__main__':
    unittest.main()
