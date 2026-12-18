"""CPU-only checks for the H3 protocol report. No files, ffmpeg jobs or devices needed."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import protocol_compare as compare


BASE, TEST = 'A-default', 'A-Simple'
SCENES, SHOTS = compare.SCENES, compare.SHOTS
PROTO = {'NCCL_PROTO': 'allreduce:Simple'}
ORDER = '0,3,1,4'


def configs():
    return {k:dict(variant=k, order='0,3,1,4', gpu_group='numa0', policy='default',
                   cmd=['numactl','--cpunodebind=0','--membind=0','vllm','serve','model'],
                   nccl_override={} if k == BASE else PROTO.copy())
            for k in (BASE,TEST)}


def samples(group):
    order = SHOTS[:2] + (SCENES if group == BASE else SCENES[::-1])
    result = {}
    for i,shot in enumerate(order,1):
        seconds = 90 if i <= 2 else SCENES.index(shot) + (10 if group == BASE else 8)
        result[shot] = dict(shot=shot, seq=i, variant=group, warmup=i<=2, job=group+shot,
                            start_epoch=i*100, end_epoch=i*100+seconds,
                            api_s=seconds, engine_s=seconds-1, encode_s=.5, mean_w=1000,
                            gpu_wh=.25*seconds, peak_mib=40000+seconds, max_c=60,
                            busy_samples=15,gen5x16_busy=15,
                            media=dict(request_sha256='fake-'+shot, ok=True, issues=[]))
    return result


class TestProtocols(unittest.TestCase):
    def test_protocol_only(self):
        plan = dict(variants=[TEST,BASE], warmups=2, measured=3, gpu_group='numa0',
                    protocol='Simple',orders={'A':ORDER})
        conf = configs()
        self.assertEqual(compare.settings(plan,conf), (TEST,'NCCL_PROTO','allreduce:Simple'))
        for key,value in [('order','0,1,3,4'), ('cmd',['other']), ('trace', True),
                          ('nccl_override',{}), ('nccl_override', dict(PROTO,NCCL_ALGO='Tree')),
                          ('nccl_override',dict(NCCL_PROTO='allreduce:LL'))]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                compare.settings(plan, {BASE:conf[BASE],TEST:dict(conf[TEST], **{key:value})})

    def test_numa1_group_and_other_profile(self):
        order = '5,8,6,9'
        plan = dict(variants=[BASE,'A-min8'], warmups=2, measured=3, gpu_group='numa1',
                    protocol='min8', orders={'A':order})
        conf = configs()
        conf['A-min8'] = dict(conf.pop(TEST), variant='A-min8', nccl_override={'NCCL_MIN_CTAS':'8'})
        for cfg in conf.values():
            cfg.update(order=order,gpu_group='numa1')
            cfg['cmd'][1:3] = ['--cpunodebind=1','--membind=1']
        self.assertEqual(compare.settings(plan,conf), ('A-min8','NCCL_MIN_CTAS','8'))
        with self.assertRaisesRegex(ValueError,'NUMA'):
            compare.settings(dict(plan,orders={'A':ORDER}),conf)
        for cfg in conf.values():
            cfg['cmd'][1] = '--cpunodebind=0'
        with self.assertRaisesRegex(ValueError,'launch'):
            compare.settings(plan,conf)

    def test_workers_must_all_match(self):
        workers = [dict(pid=100+i,index=g) for i,g in enumerate([0,3,1,4])]
        env = dict.fromkeys(compare.audit.ALLOW)
        env.update(CUDA_VISIBLE_DEVICES=ORDER,CUDA_DEVICE_ORDER='PCI_BUS_ID')
        audit = [dict(pid=w['pid'],gpu=w['index'],env=env.copy()) for w in workers]
        compare.check_workers(workers,audit,'NCCL_PROTO',None,ORDER)
        with self.assertRaises(ValueError):
            compare.check_workers(workers,audit[:3],'NCCL_PROTO',None,ORDER)
        for row in audit:
            row['env'].update(PROTO)
        compare.check_workers(workers,audit,'NCCL_PROTO',PROTO['NCCL_PROTO'],ORDER)
        for key,value in [('NCCL_PROTO', None), ('NCCL_P2P_LEVEL', 'LOC'),
                          ('CUDA_VISIBLE_DEVICES', '0,1,3,4')]:
            bad = deepcopy(audit)
            bad[3]['env'][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                compare.check_workers(workers,bad,'NCCL_PROTO',PROTO['NCCL_PROTO'],ORDER)
        del audit[0]['env']['NCCL_PROTO']
        with self.assertRaises(ValueError):
            compare.check_workers(workers,audit,'NCCL_PROTO',None,ORDER)

    def test_sequence_and_hot_summary(self):
        data = samples(TEST)
        with patch.object(compare,'load',side_effect=lambda p:data[p.parent.name]):
            ordered = compare.sequence(Path(TEST))
            self.assertEqual([row['shot'] for row in ordered], ['warm1','warm2','keeper','aerial','bowl'])
            for key,value in [('seq',3), ('warmup',True), ('start_epoch',200)]:
                with self.subTest(field=key), patch.dict(data['bowl'], {key:value}), self.assertRaises(ValueError):
                    compare.sequence(Path(TEST))
        summary = compare.summary(data)
        self.assertEqual(summary['medians']['api_s'],9)
        self.assertEqual(summary['totals']['api_s'],27)
        self.assertEqual(summary['peak_mib'],40010)
        self.assertEqual(summary['busy_samples'],45)

    def test_pair_by_name(self):
        def fake_media(root, row, ref):
            self.assertEqual(row['request_sha256'],ref['request_sha256'])
            row['vs_default'] = dict(request_equal=True, file_equal=False, video_equal=False,
                                     audio_equal=False, ssim_frames=124, ssim_mean=.93, ssim_min=.83)

        a,b = samples(BASE),samples(TEST)
        with patch.object(compare.quality,'compare',side_effect=fake_media) as media:
            rows = compare.pair(Path('.'),a,b)
            self.assertEqual(media.call_count,3)
            self.assertEqual([r['test_seq'] for r in rows], [5,4,3])
            self.assertEqual([r['api_s_saved'] for r in rows], [2,2,2])
            self.assertEqual(rows[0]['api_s_saved_pct'],20)
            self.assertFalse(rows[0]['audio_equal'])
            for shot in ('warm1','bowl'):
                with patch.dict(b[shot]['media'],request_sha256='x'), self.assertRaisesRegex(ValueError,'request'):
                    compare.pair(Path('.'),a,b)

    def test_physical_cards_and_order(self):
        root = Path('fake')
        plan = dict(variants=[TEST,BASE], warmups=2, measured=3, gpu_group='numa0',
                    protocol='Simple',orders={'A':ORDER})
        files = {root/'plan.json':plan}
        for name,cfg in configs().items():
            folder = root/name
            start = 600 if name == BASE else 0
            files[folder/'config.json'] = dict(cfg,start_epoch=start,ready_epoch=start+10)
            workers = [dict(pid=100+i,index=g,uuid=f'uuid-{i}',pci_bus_id=f'bus-{i}')
                       for i,g in enumerate([0,3,1,4])]
            files[folder/'rank.json'] = dict(workers=workers)
            env = dict.fromkeys(compare.audit.ALLOW)
            env.update(CUDA_VISIBLE_DEVICES=ORDER,CUDA_DEVICE_ORDER='PCI_BUS_ID',**cfg['nccl_override'])
            files[folder/'audit.json'] = dict(workers=[
                dict(pid=w['pid'],gpu=w['index'],env=env) for w in workers])

        def mock_inspect(folder, order):
            rows = samples(folder.name)
            for r in rows.values():
                r['start_epoch'] += files[folder/'config.json']['start_epoch']
                r['end_epoch'] += files[folder/'config.json']['start_epoch']
            return rows

        with (patch.object(Path,'glob',return_value=[root/TEST,root/BASE]),
              patch.object(compare,'load',side_effect=files.__getitem__),
              patch.object(compare.rank_check,'check_directory',side_effect=lambda d,o:files[d/'rank.json']),
              patch.object(compare,'inspect',side_effect=mock_inspect),
              patch.object(compare,'pair',return_value=[])):
            report = compare.analyze(root)
            self.assertEqual(report['launch_order'],[TEST,BASE])
            self.assertEqual(report['total_saved_pct']['api_s'],18.182)
            def same_order(folder, order):
                rows = mock_inspect(folder,order)
                for i,s in enumerate(SCENES,3):
                    rows[s]['seq'] = i
                return rows
            with patch.object(compare,'inspect',side_effect=same_order), self.assertRaisesRegex(ValueError,'reverse'):
                compare.analyze(root)
            with patch.dict(plan,variants=[BASE,TEST]), self.assertRaisesRegex(ValueError,'groups overlap'):
                compare.analyze(root)
            files[root/BASE/'rank.json']['workers'][2]['uuid'] = 'changed'
            with self.assertRaisesRegex(ValueError,'physical devices'):
                compare.analyze(root)


if __name__ == '__main__':
    unittest.main()
