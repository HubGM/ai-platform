"""CPU-only E15 baseline isolation, matched three-way analysis and cohort statistics."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import e15_replay as replay


EXACT = dict(file_equal=True, video_equal=True, audio_equal=True, ssim_frames=124,
             ssim_mean=1., ssim_min=1., ssim_min_frame=0)
SPEC = dict(case='fresh', name='fresh-01', warmup=False, predicted_valid=39815)


def sample(variant, seconds, enabled):
    route = {} if variant == 'native' else dict(
        tokens_per_rank=19936, sp_valid=39815, chunks=4 if enabled else 1,
        sp_transport='ce' if enabled else 'native')
    return dict(req={'seed':1}, route=route,
                metrics={k:seconds for k in ('api_s','stage_s','peak_mib','gpu_wh')})


def samples(name, durations=(40.,35.,30.), enabled=True):
    return {v:{name:sample(v,t,enabled and v=='e15')}
            for v,t in zip(replay.VARIANTS,durations,strict=True)}


class TripleTests(unittest.TestCase):
    def test_stock_has_no_service_loader_or_policy(self):
        with TemporaryDirectory() as tmp, patch.object(replay.run,'run') as run:
            folder = replay.destination(Path(tmp), 'native')
            folder.mkdir()
            self.assertEqual(folder.name,'A-default')
            replay.launch(folder,['job'])
            run.assert_called_once_with(folder,'A-default',['job'],False,False,group='numa0')
            for f in ('e9-overlay','middleware','schedule.json','policy.json','sp.json','e15.json'):
                (folder/f).touch()
                with self.assertRaisesRegex(ValueError,'native replay injection'):
                    replay.launch(folder,['job'])
                (folder/f).unlink()
            self.assertEqual(run.call_count,1)

    def test_reject_inconsistent_requests_and_layouts(self):
        for variant, key, change in [('native','req',dict(seed=77)),('e13','req',dict(seed=2)),
                                     ('e15','req',dict(seed=3)),('native','route',dict(chunks=4)),
                                     ('e15','route',dict(tokens_per_rank=19936,sp_valid=39826))]:
            batch = samples(SPEC['name'])
            batch[variant][SPEC['name']][key] = change
            with self.assertRaisesRegex(ValueError,'requests'):
                replay.compare('forward',SPEC,batch)

    def test_file_and_decoded_media_both_checked_against_native(self):
        batch = samples(SPEC['name'])
        native = batch['native'][SPEC['name']]
        for target in ('e13','e15'):
            for field,value in [('file_equal',False), ('audio_equal',False), ('video_equal',False),
                                ('ssim_frames',123), ('ssim_min',.9999)]:
                def diff(a,b):
                    self.assertIs(a,native)
                    return {**EXACT,field:value} if b is batch[target][SPEC['name']] else EXACT
                with patch.object(replay.previous.e11,'compare_media',side_effect=diff) as compare:
                    row = replay.compare('reverse',SPEC,batch)
                    self.assertEqual(compare.call_count,2)
                    self.assertFalse(row['exact'])
                    self.assertEqual(row[target+'_vs_native_'+field],value)

    def test_incremental_and_native_denominators_keep_slow_boundary(self):
        with patch.object(replay.previous.e11,'compare_media',return_value=EXACT):
            rows = [replay.compare('forward',dict(SPEC,case=case,warmup=case=='standard'),
                                   samples(SPEC['name'],times,case=='fresh'))
                    for case,times in [('standard',(1.,1.,999.)), ('returning',(15.,14.,13.)),
                                       ('fresh',(40.,32.,28.)), ('boundary',(10.,12.,14.))]]
        groups = {r['case']:r for r in replay.summary(rows)}
        self.assertEqual(groups['all']['pairs'],3)
        self.assertEqual(groups['all']['e15_peak_mib'],28.)
        novel = groups['new']
        self.assertEqual((novel['pairs'],novel['e15_both'],novel['exact']),(2,1,2))
        self.assertAlmostEqual(novel['native_mean_api_s'],25.)
        self.assertAlmostEqual(novel['e15_vs_native_api_s_saved_pct'],16.)
        self.assertAlmostEqual(novel['e13_vs_native_stage_s_saved_pct'],12.)
        self.assertAlmostEqual(novel['gpu_wh_saved_pct'],100*(1-42/44))
        self.assertAlmostEqual(groups['boundary']['e15_vs_native_api_s_saved_pct'],-40.)
        with self.assertRaises(ValueError):
            replay.summary(rows+[dict(rows[-1], native_api_s=float('nan'))])
        rows[-1].pop('native_api_s')
        with self.assertRaises(ValueError):
            replay.summary(rows)

    def test_six_launch_directories_and_full_audit(self):
        """Exercise the writer and reader together without starting CUDA, HTTP or ffmpeg."""
        inputs = [(n,'input.png',b'img','warm',1) for n in ('warm1','aerial')]
        texts = list(map(str,range(33)))
        batches = {order:replay.workload(inputs,texts[:13],texts[13:25],texts[25:],order,len,39734)
                   for order in replay.ORDERS}
        policy, sp, extra = {'19904':4}, {'first':7}, {'checksum':'test'}
        data = inputs, batches, 'key', policy, sp
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(replay.e11_tune,'OUTPUT',root))
        self.enterContext(patch.object(replay.e11_tune,'identity',return_value=('key',)))
        self.enterContext(patch.object(replay.e9_overlay,'files'))
        self.enterContext(patch.object(replay.run,'note'))
        self.enterContext(patch('builtins.print'))
        def save(trial,*args):
            (trial/'scripts').symlink_to(replay.HERE,target_is_directory=True)
        self.enterContext(patch.object(replay.provenance,'save',side_effect=save))
        launched = []
        def start(folder,jobs):
            launched.append(folder)
            for job in jobs:
                (folder/job[0]).mkdir()
                (folder/job[0]/'timing.json').touch()
        with patch.object(replay,'launch',side_effect=start):
            out = replay.execute(data,extra)
        self.assertEqual([p.parent.name for p in launched],['native','e13','e15','e15','e13','native'])
        self.assertEqual([p.name for p in launched],
                         ['A-default','A-service','A-service','A-service','A-service','A-default'])
        self.enterContext(patch.object(replay.previous.e11,'provenance',return_value={'adapter':{'file':'lora'}}))
        self.enterContext(patch.object(replay.previous.e11,'compare_media',return_value=EXACT))
        self.enterContext(patch.object(replay.e15_overlay,'tables',side_effect=lambda p,s,e,k:(p,e)))
        def inspect(folder,specs,table,snapshot,**kwargs):
            variant = folder.parent.name
            self.assertEqual(table,None if variant=='native' else policy)
            self.assertEqual(snapshot,extra if variant=='e15' else None)
            t = launched.index(folder)*100+10
            cfg = dict(start_epoch=t,ready_s=2,cmd=['--lora-path','lora'])
            return cfg,t+90,{s['name']:sample(variant,40.,False) for s in specs}
        self.enterContext(patch.object(replay.previous,'inspect_launch',side_effect=inspect))
        replay.analyze(out,data,extra)
        def read(stem):
            with (out/(stem+'.csv')).open() as f:
                return list(csv.DictReader(f))
        self.assertEqual(len(read('starts')),6)
        self.assertEqual(len(read('pairs')),35)
        self.assertEqual({r['case']:int(r['pairs']) for r in read('summary')},
                         {'returning':13,'fresh':12,'long':6,'boundary':2,'new':20,'all':33})
        (launched[-1]/'e15.json').touch()
        with self.assertRaisesRegex(ValueError,'native replay injection'):
            replay.analyze(out,data,extra)
