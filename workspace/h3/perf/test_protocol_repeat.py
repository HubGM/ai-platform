"""Offline cross-round aggregation and publication checks."""
import csv
import unittest
from unittest.mock import patch

import protocol_repeat as repeat
from report import SHOTS


BASE, TEST = repeat.BASE, 'A-buf1'


def session(number):
    """Independent groups with a speedup in round one and regression in round two."""
    launch = [BASE,TEST] if number == 1 else [TEST,BASE]
    samples = {}
    for index,name in enumerate(launch):
        batch = samples[name] = {}
        for i,shot in enumerate(SHOTS,1):
            api = (10 if number == 1 else 20) + (0 if name == BASE else (-2 if number == 1 else 1))
            if i <= 2:
                api = 200
            seq = i if i <= 2 or not index else 8-i
            digest = f'digest-{name}-{shot}'
            if number == 2 and name == TEST and shot == 'bowl':
                digest += '-new'
            media = dict(request_sha256='private-'+shot, ok=True, issues=[], path='/private/clip.mp4')
            if name == TEST:
                media['vs_default'] = dict(reference_sha256=f'digest-{BASE}-{shot}', request_equal=True,
                                           file_equal=False, video_equal=False, audio_equal=False,
                                           ssim_mean=.99, ssim_min=.96, ssim_frames=124)
            batch[shot] = dict(seq=seq, variant=name, job=f'private-{number}-{name}-{shot}',
                               media=media, sha256=digest, api_s=api, engine_s=api-1, encode_s=.45,
                               mean_w=1000.,gpu_wh=10.,peak_mib=50000)
    with patch.object(repeat.single.quality,'compare'):
        paired = repeat.single.pair(None, samples[BASE], samples[TEST])
    report = dict(base=BASE, test=TEST, order='0,3,1,4', launch_order=launch, samples=samples,
                  override={'NCCL_BUFFSIZE':'1048576'}, paired=paired)
    return dict(start=100*number,end=100*number+95,context={'cards':['private-GPU']},report=report)


class TestProtocolRepeat(unittest.TestCase):
    def setUp(self):
        self.a,self.b = session(1),session(2)

    def test_weighted_savings_and_repeatability(self):
        result = repeat.combine(self.a,self.b)
        self.assertEqual(result['rounds'][0]['api_s']['saved_pct'],20)
        self.assertEqual(result['rounds'][1]['api_s']['saved_pct'],-5)
        self.assertEqual(result['totals']['api_s'], dict(base=90,test=87,saved=3,saved_pct=3.333))
        self.assertEqual(result['totals']['engine_s']['base'],84)
        self.assertTrue(all(result['repeat_file_equal'][BASE].values()))
        self.assertFalse(result['repeat_file_equal'][TEST]['bowl'])
        self.assertTrue(result['repeat_file_equal'][TEST]['keeper'])

    def test_csv_allowlist(self):
        self.a['report']['paired'][0].update(path='/private/clip.mp4', request_sha256='do-not-publish')
        table = repeat.public_csv(repeat.combine(self.a,self.b)['paired'])
        self.assertEqual(table.count('\n'),7)
        self.assertNotIn('\r',table)
        for field in ('private','sha256','digest','path','do-not-publish','uuid'):
            self.assertNotIn(field,table)
        rows = list(csv.DictReader(table.splitlines()))
        self.assertEqual([r['base_seq'] for r in rows],list('345543'))
        self.assertEqual([r['first'] for r in rows], [BASE]*3+[TEST]*3)
        self.assertTrue(all(r['ssim_mean']=='0.99' for r in rows))
        self.assertEqual(rows[0]['test_repeat_equal'],'False')

    def test_independent_sessions(self):
        for change in (dict(start=150), dict(context={'cards':['other']})):
            with patch.dict(self.b,change), self.assertRaises(ValueError):
                repeat.combine(self.a,self.b)
        for change in (dict(launch_order=[BASE,TEST]), dict(order='5,8,6,9'), dict(override={})):
            with patch.dict(self.b['report'],change), self.assertRaises(ValueError):
                repeat.combine(self.a,self.b)
        self.b['report']['samples'][TEST]['warm2']['job'] = self.a['report']['samples'][TEST]['warm2']['job']
        with self.assertRaisesRegex(ValueError,'reused job'):
            repeat.combine(self.a,self.b)

    def test_invalid_pair_or_request(self):
        report = self.b['report']
        for shot in ('warm2','bowl'):
            with patch.dict(report['samples'][BASE][shot]['media'],request_sha256='different'), \
                    self.assertRaisesRegex(ValueError,'request'):
                repeat.combine(self.a,self.b)
        report['paired'][2]['api_s_saved'] = 100
        with self.assertRaisesRegex(ValueError,'stale'):
            repeat.combine(self.a,self.b)

    def test_same_shot_order_rejected(self):
        report = self.b['report']
        for name in (BASE,TEST):
            for shot in ('bowl','keeper'):
                report['samples'][name][shot]['seq'] = self.a['report']['samples'][name][shot]['seq']
        for row in report['paired']:
            row['base_seq'],row['test_seq'] = row['test_seq'],row['base_seq']
        with self.assertRaisesRegex(ValueError,'order across'):
            repeat.combine(self.a,self.b)


if __name__ == '__main__':
    unittest.main()
