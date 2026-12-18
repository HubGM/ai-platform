import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import e9_overlay
import e12_bench
import e12_ce
import e12_compare
import e12_profile
import e12_run


class ControlTests(unittest.TestCase):
    def test_budget_has_no_free_time_on_unsplit(self):
        row=dict(input_ms=11.8,sdpa_ms=51.,output_ms=4.9)
        self.assertAlmostEqual(e12_profile.elapsed(row,14,0),67.7)
        choices=e12_profile.budget([row])
        self.assertEqual(len(choices),13)
        self.assertEqual(max(choices,key=lambda r:r['ms_saved_slowdown_0'])['first'],3)
        self.assertGreater(choices[2]['ms_saved_slowdown_0'],choices[10]['ms_saved_slowdown_0'])

    def test_require_both_lengths(self):
        items=[dict(valid=v,layer='all',name=f'overlap_{h}',median_ms=ms,native_saved_ms=5.,
                    serial_saved_ms=4.,trace_min_shared_ms=1.,candidate=True)
               for h,ms in [(3,61.),(7,60.)] for v in e12_run.VALID]
        self.assertEqual(e12_run.select(items),7)
        for k, value in (('candidate',False),('serial_saved_ms',0.),('native_saved_ms',3.2),
                         ('trace_min_shared_ms',0.),('valid',39808)):
            self.assertEqual(e12_run.select(items[:-1]+[dict(items[-1],**{k:value})]),3)
        with self.assertRaises(ValueError):
            e12_run.select(items[1:2])

    def test_counterbalanced_client(self):
        a,b=(e12_run.plan(7,order) for order in e12_run.ORDERS)
        self.assertEqual([s['name'] for s in a[3:]], [s['name'] for s in b[3:][::-1]])
        for specs in (a,b):
            self.assertEqual(len(specs),12)
            for i in range(3):
                self.assertEqual({r['sp'] for r in specs[3+i::3]}, {'native','serial_7','overlap_7'})
            self.assertTrue(all(s['mode']=='tuned' for s in specs))

    def test_transport_receipts(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)/'A-heads'
            folder.mkdir()
            cfg={'19904':dict(chunks=4,reuse=True,median_ms=34.,baseline_ms=55.)}
            for k,v in [('schedule',['tuned']*3),('heads',['native','overlap_7','serial_7']),
                        ('transport','ce'),('policy',cfg)]:
                (folder/f'{k}.json').write_text(json.dumps(v))
            payload=e9_overlay.files(folder)
            self.assertIn('e12_ce.py',payload)
            self.assertIn(b'from e12_ce import attention',payload['minimax_h3_blocks.py'])
            (folder/'transport.json').write_text('"unknown"')
            with self.assertRaises(ValueError):
                e9_overlay.files(folder)

    def test_disjoint_read_write_regions(self):
        import torch
        with patch.object(e12_ce,'SHAPE',(1,8,28,2)),patch.object(e12_ce,'ELEMENTS',448):
            for h in range(1,14):
                buf=torch.zeros(4*448,dtype=torch.int32)
                a,b=e12_ce.views(buf,h)
                for i,t in enumerate((a,b),1):
                    self.assertEqual(t.shape,(4,2,8,h if i==1 else 14-h,2))
                    t.fill_(i)
                self.assertEqual((buf==1).sum().item(),4*2*8*h*2)
                self.assertTrue(torch.all(b==2))

    def test_peer_trace_excludes_local_copy(self):
        events=[dict(ph='X',cat='gpu_memcpy',name='Memcpy PtoP (Device -> Device)',ts=i*1000,dur=500,
                     args=dict(fromDevice=1,toDevice=3,inDevice=1,stream=2,bytes=1024**2))
                for i in range(8)]
        events.extend(dict(ph='X',cat='kernel',name='cudnn_sdpa',ts=i*1000,dur=2000,
                           args=dict(device=1,stream=1)) for i in (3,6))
        events.append(dict(ph='X',cat='gpu_memcpy',name='Memcpy DtoD',ts=0,dur=9900,args={}))
        result=e12_bench.timeline(events,1,39777,'overlap_3','ce')
        self.assertEqual((result['copy_ms'],result['shared_ms']),(4.,2.))
        self.assertEqual((result['input_shared_ms'],result['output_shared_ms']),(1.,1.))
        events[0]['args']['toDevice']=2
        with self.assertRaises(ValueError):
            e12_bench.timeline(events,1,39777,'overlap_3','ce')

    def test_paired_analysis_excludes_warmups(self):
        metrics={f'{mode}_{metric}':v for mode,v in [('native',100),('serial',105),('overlap',90)]
                 for metric in ('api_s','stage_s','gpu_wh')}
        row=dict(warmup=False,**metrics)
        self.assertAlmostEqual(e12_compare.totals([row,dict(row,warmup=True,overlap_api_s=300)])[0]['saved_vs_native_pct'],10.)

    def test_opt_in_requires_replay_benefit_and_fidelity(self):
        import hashlib
        rows=[]
        for order in e12_run.ORDERS:
            for shot in ('warm1',*e12_run.SHOTS):
                row=dict(shot=shot,order=order,first=7,valid=39804 if shot in ('keeper','aerial') else 39777,
                         warmup=shot=='warm1')
                for mode,ms in [('native',32.),('serial',31.9),('overlap',30.)]:
                    for metric in ('stage_s','api_s','gpu_wh'):
                        row[f'{mode}_{metric}']=ms
                    for k in ('file_equal','video_equal','audio_equal'):
                        row[f'{mode}_{k}']=True
                    row[f'{mode}_ssim_min']=1.
                    row[f'{mode}_ssim_frames']=124
                rows.append(row)
        hashes={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in ('e12_ce.py','e12_sp.py','e12_overlay.py')}
        report=dict(key='abc',hashes=hashes,rows=rows,transport='ce')
        self.assertEqual(e12_compare.sp_policy(report,'abc')['first'],7)
        for other in (dict(report,key='wrong'),dict(report,rows=rows[:4]),
                      dict(report,rows=[dict(row,valid=39777) for row in rows]),
                      dict(report,rows=[dict(row,native_api_s=33.,overlap_api_s=31.5) for row in rows]),
                      dict(report,rows=[dict(row,overlap_stage_s=-1.) for row in rows]),
                      dict(report,rows=[dict(row,overlap_api_s=31.8) for row in rows]),
                      dict(report,rows=[dict(rows[0],serial_audio_equal=False),*rows[1:]])):
            with self.assertRaises(ValueError):
                e12_compare.sp_policy(other,'abc')
