"""Test offline E7/E8 report data without CUDA or any private captures."""
from decimal import Decimal
import json
from pathlib import Path
import re
import unittest
from unittest.mock import patch

import tp_timeline as page


def event(name,offset,us):
    start = Decimal('6735761676478.611')
    return dict(cat='kernel',ph='X',pid=111222333,tid=444555666,name=name,
                ts=start+offset,dur=us,args=dict(stream=7,device=0,extra='PRIVATE'))


class TimelineTests(unittest.TestCase):
    def test_keep_only_relative_times_and_measured_overlap(self):
        nccl = 'ncclDevKernel_AllReduce_PRIVATE'
        raw = [event(nccl,20,10),event(nccl,0,10),event('void cutlass::gemm_PRIVATE',5,20),
               event('_hidden',15,2),dict(event(nccl,0,1000),cat='cpu_op')]
        data = page.intervals(raw,0,'native')
        self.assertEqual(data,dict(lanes=[[[0,10000],[20000,10000]],[[5000,20000]],[[15000,2000]]],
                                   shared=0.01,pct=50))
        for name in ('PRIVATE','673576','111222','444555','hidden'):
            self.assertNotIn(name,json.dumps(data))
        with self.assertRaisesRegex(ValueError,'collective count'):
            page.intervals(raw,0,'dual4')
        with self.assertRaisesRegex(ValueError,'device'):
            page.intervals(raw,1,'native')

    def test_timing_median_of_slowest_ranks(self):
        rows = [dict(iteration=i,name='native',rank0_ms=i,rank1_ms=i+1,
                     rank2_ms=i+2,rank3_ms=i+3,slowest_ms=i+3) for i in range(1,27)]
        s = dict(median_ms='16.5',bitwise='True',extra='PRIVATE')
        self.assertEqual(page.metrics(s,rows,'native'),dict(ms=16.5,exact=True))
        for bad in [rows[:-1],rows+[rows[-1]],rows[:-1]+[dict(rows[-1],slowest_ms=26)]]:
            with self.assertRaises(ValueError):
                page.metrics(s,bad,'native')
        with self.assertRaises(ValueError):
            page.metrics(dict(s,median_ms=12),rows,'native')

    def test_published_report_contains_only_expected_series(self):
        html = (page.ROOT/'docs/h3/E78-timeline.html').read_text()
        self.assertLess(len(html.encode()),400000)
        self.assertNotRegex(html,r'(?i)https?://|/lfs\d|GP[U]-[\da-f]{8}|ncclDevKernel|cutlass::|"(?:pid|tid|uuid)"')
        raw = re.search(r'<script type="application/json" id="data">([^<]+)</script>',html)
        layers = json.loads(raw[1])
        self.assertEqual(list(layers),['0','24','49'])
        for table in layers.values():
            self.assertEqual(table.keys(),page.METHODS.keys())
            for key,row in table.items():
                self.assertEqual(set(row),{'ms','exact','ranks'})
                self.assertEqual(len(row['ranks']),4)
                for r in row['ranks']:
                    self.assertEqual(set(r),{'shared','pct','lanes'})
                    self.assertEqual(len(r['lanes']),3)
                    self.assertEqual(len(r['lanes'][0]),page.METHODS[key])
                    self.assertEqual(r['shared']>0,key in ('single4','dual4'))
                    for lane in r['lanes']:
                        for start,width in lane:
                            self.assertTrue(0<=start<start+width<10**9)
        with patch.object(page,'collect',side_effect=lambda p,n:layers[str(n)]):
            self.assertEqual(html,page.build(Path('unused')))
