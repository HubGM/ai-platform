"""CPU-only E3 log attribution, paired results and integrity tests."""
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import call, patch

import compile_compare as study
from report import SHOTS

BASE, TEST = study.BASE, study.TEST
GPUS = [0,3,1,4]
ORDER = '0,3,1,4'
WORKERS = [dict(rank=i,pid=12300+i,index=g,uuid=f'GPU-{g}',pci_bus_id=f'bus-{g}')
           for i,g in enumerate(GPUS)]
REGIONS = [f"(DiffusionWorker_SP{i//2}_TP{i%2} pid={12300+i}) INFO "
           "Regional compilation applied to 52 module(s) for repeated blocks ['MiniMaxH3DiTBlock']."
           for i in range(4)]


def warning(i, text):
    return (f'[rank{i}]:W1218 08:02:29.220000 {12300+i} torch/_dynamo/convert_frame.py:2008] '
            f'[17/8] {text}')


def fixture():
    cmd = ['numactl','--cpunodebind=0','--membind=0','vllm','serve','model','--omni',
           '--num-gpus','4','--tensor-parallel-size','2','--usp','2','--ring','1',
           '--task-type','fl2va','--lora-backend','peft','--text-encoder-tp-size','4',
           '--vae-patch-parallel-size','4','--diffusion-attention-backend','CUDNN_ATTN']
    plan = dict(compile_study=True, variants=[BASE,TEST], orders={'A':ORDER},
                gpu_group='numa0',warmups=2,measured=3)
    configs = {name:dict(variant=name,cmd=cmd.copy(),gpu_group='numa0',policy='default',order=ORDER,compile_study=True,
                         start_epoch=1000*i,ready_epoch=1000*i+10,ready_s=10)
               for i,name in enumerate(plan['variants'])}
    return plan,configs


def mock_samples(folder, order):
    records = {}
    for i,shot in enumerate(SHOTS,1):
        base = folder.name == BASE
        seq = i if base or i <= 2 else 8-i
        start = 100*seq + (0 if base else 1000)
        api = 70 if i <= 2 else 40 if base else 36
        media = dict(ok=True,issues=[],request_sha256=shot)
        if not base:
            media['vs_default'] = dict(reference_sha256=BASE+shot, request_equal=True, file_equal=False,
                                       video_equal=False,audio_equal=False,ssim_mean=.98,ssim_min=.85,ssim_frames=124)
        records[shot] = dict(shot=shot,variant=folder.name,seq=seq,job=folder.name+shot,media=media,
                             sha256=folder.name+shot,start_epoch=start,end_epoch=start+api,
                             api_s=api,engine_s=api-1,encode_s=.5,mean_w=1000,gpu_wh=10,peak_mib=50000,
                             max_c=65,busy_samples=100,gen5x16_busy=100)
    return records


class TestCompileCompare(unittest.TestCase):
    def test_interleaved_warnings(self):
        lines = REGIONS + [
            warning(1,'torch._dynamo hit config.recompile_limit (8)'),
            warning(0,'torch._dynamo hit config.accumulated_recompile_limit (256)'),
            warning(0,'last reason: 17/7: size mismatch'),
            warning(1,'last reason: 17/7: self.layer_index == 7 # private'),
            warning(2,'torch._dynamo hit config.recompile_limit (8)'),
            warning(2,'last reason: 17/7: tensor shape mismatch'),
        ]
        stats = study.compilation(lines,WORKERS)
        self.assertEqual(stats['recompile_limit_hits'],2)
        self.assertEqual(stats['layer_index_hits'],1)
        self.assertEqual(stats['workers'][1]['layer_index_hits'],1)
        self.assertEqual(stats['workers'][1]['limits'][0]['reason'],'17/7: self.layer_index == 7')
        self.assertEqual([r['rank'] for r in stats['other_limits']],[0,2])
        self.assertEqual(stats['other_limits'][0]['threshold'],256)

    def test_no_or_incomplete_warnings(self):
        self.assertEqual(study.compilation(REGIONS,WORKERS)['limits_by_name'],{})
        lines = REGIONS + [warning(2,'torch._dynamo hit config.recompile_limit (8)')]
        self.assertEqual(study.compilation(lines,WORKERS)['missing_reasons'],1)

    def test_pid_and_block_count(self):
        hit = warning(1,'torch._dynamo hit config.recompile_limit (8)')
        for logs in (REGIONS[:3], REGIONS + [hit.replace('rank1','rank0')],
                     REGIONS + [hit.replace('12301','12309')], REGIONS + [hit.split('] ')[-1]],
                     [REGIONS[0].replace('52 module','51 module'), *REGIONS[1:]]):
            with self.assertRaises(ValueError):
                study.compilation(logs,WORKERS)

    def test_settings(self):
        plan,configs = fixture()
        self.assertEqual(study.settings(plan,configs),ORDER)
        self.assertEqual(study.settings(dict(plan,variants=[TEST,BASE]),configs),ORDER)
        for change in [dict(cmd=['vllm']),dict(nccl_override={'NCCL_ALGO':'Tree'}),
                       dict(trace=True),dict(eager=True),dict(order='0,1,3,4')]:
            with patch.dict(configs[TEST],change), self.assertRaises(ValueError):
                study.settings(plan,configs)
        for cfg in configs.values():
            cfg['cmd'].append('--enforce-eager')
        with self.assertRaisesRegex(ValueError,'launch'):
            study.settings(plan,configs)

    def test_both_receipts_and_csv(self):
        root = Path('session')
        plan,configs = fixture()
        files = {root/'plan.json':plan}
        env = dict.fromkeys(study.single.audit.ALLOW)
        env.update(CUDA_VISIBLE_DEVICES=ORDER,CUDA_DEVICE_ORDER='PCI_BUS_ID')
        observed = [dict(gpu=w['index'],pid=w['pid'],env=env.copy()) for w in WORKERS]
        for name,cfg in configs.items():
            files[root/name/'config.json'] = cfg
            files[root/name/'rank.json'] = dict(workers=WORKERS,order=GPUS)
            files[root/name/'audit.json'] = dict(workers=observed)
        with (patch.object(study,'load',side_effect=files.__getitem__),
              patch.object(study.rank_check,'check_directory',return_value=dict(workers=WORKERS,order=GPUS)),
              patch.object(study.compile_patch,'verify',side_effect=lambda path:'private-'+path.name) as verify,
              patch.object(Path,'open',side_effect=lambda **kw:StringIO('\n'.join(REGIONS))),
              patch.object(study.single,'inspect',side_effect=mock_samples),
              patch.object(study.single.quality,'compare')):
            result = study.analyze(root)
            self.assertEqual(verify.call_args_list,[call(root/BASE),call(root/TEST)])
            self.assertEqual(result['total_saved_pct']['api_s'],10)
            self.assertEqual(result['summary'][TEST]['warmups']['warm2']['api_s'],70)
            self.assertEqual(result['summary'][BASE]['recompile_limit_hits'],0)
            rows = study.startup_rows([result])
            self.assertEqual([r['variant'] for r in rows],[BASE,TEST])
            self.assertEqual(rows[0]['warm1_api_s'],70)
            self.assertFalse(rows[1]['warm2_matches_default'])
            self.assertEqual(rows[1]['hot_api_s'],108)
            self.assertNotIn('private',study.repeat.public_csv(rows))
            table = study.public_csv(result)
            self.assertEqual(table.count('\n'),4)
            for token in ('\r','private','pid','sha256','GPU-','job'):
                self.assertNotIn(token,table)
            with patch.dict(observed[2]['env'], NCCL_P2P_LEVEL='LOC'), self.assertRaises(ValueError):
                study.analyze(root)
            with patch.dict(configs[TEST],start_epoch=0), self.assertRaises(ValueError):
                study.analyze(root)


if __name__ == '__main__':
    unittest.main()
