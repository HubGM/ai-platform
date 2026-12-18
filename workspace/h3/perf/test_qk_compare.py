"""E6 validation tests with synthetic jobs and CPU-only checks."""
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import qk_compare as study
import qk_overlay

BASE, TEST = study.BASE, study.TEST
ORDER = '0,3,1,4'
WORKERS = [dict(pid=40+i,index=g,uuid=f'GPU-{g}',pci_bus_id=f'bus-{g}') for i,g in enumerate([0,3,1,4])]


def log(name, workers=WORKERS):
    lines = []
    for i,w in enumerate(workers):
        sp,tp = divmod(i,len(workers)//2)
        tp_label = f'_TP{tp}' if len(workers)==4 else ''
        prefix = f"(DiffusionWorker_SP{sp}{tp_label} pid={w['pid']}) INFO "
        lines.extend([prefix+'MiniMax H3 AdaLN weights remain on CPU',
                      prefix+'task=fl2v, 4 denoiser forwards (5 sigma points), rank=128 alpha=8,'])
    for seq in range(1,6):
        lines.append('Video sampling params: steps=4')
        if name == TEST:
            for i,w in enumerate(reversed(workers)):
                lines.append(('INFO ' if i%2 else '')+f"E6_QK pid={w['pid']} calls={seq*200} tokens=19904")
    return '\n'.join(lines)


def fixture(pair=False):
    count,group,order = ('2','pair34','3,4') if pair else ('4','numa0',ORDER)
    cmd = ['numactl','--cpunodebind=0','--membind=0','vllm','serve','FL2VA','--omni',
           '--num-gpus',count,'--tensor-parallel-size','1' if pair else '2','--usp','2','--ring','1',
           '--task-type','fl2va','--lora-backend','peft','--lora-path','adapter','--text-encoder-tp-size',count,
           '--vae-patch-parallel-size',count,'--diffusion-attention-backend','CUDNN_ATTN']
    if pair:
        cmd += ['--diffusion-offload-config','{"mode":"layer","components":["text_encoder"]}']
    plan = dict(qk_study=True,variants=[TEST,BASE],orders={'A':order},gpu_group=group,warmups=2,measured=3)
    configs = {k:dict(variant=k,cmd=cmd.copy(),gpu_group=group,policy='default',order=order,
                      qk_study=True,start_epoch=1000*i,ready_epoch=1000*i+10,ready_s=10)
               for i,k in enumerate(plan['variants'])}
    return plan,configs


def clips(folder, order):
    rows = {}
    base = folder.name == BASE
    for i,shot in enumerate(study.SHOTS,1):
        seq = i if not base or i <= 2 else 8-i
        api = 70 if i <= 2 else 35 if base else 35.02
        start = 100*seq + (1000 if base else 0)
        key = 'private-'+folder.name+shot
        (folder/shot).mkdir()
        data = shot.encode()
        (folder/shot/'h3.mp4').write_bytes(data)
        job = dict(id=key,stage_durations=dict(stage_0_gen_ms=34001.3 if base else 33998.5))
        (folder/shot/'job.json').write_text(json.dumps(job))
        sha = hashlib.sha256(data).hexdigest()
        media = dict(ok=True,issues=[],sha256=sha,request_sha256=shot,audio=dict(rms_dbfs=-31))
        if not base:
            media['vs_default'] = dict(reference_sha256=sha,request_equal=True,file_equal=True,video_equal=True,
                                       audio_equal=True,ssim_mean=1,ssim_min=1,ssim_frames=124,ssim_min_frame=0)
        rows[shot] = dict(shot=shot,variant=folder.name,seq=seq,seed=i,warmup=i<=2,sha256=sha,job=key,media=media,
                          start_epoch=start,end_epoch=start+api,api_s=api,engine_s=34,encode_s=.5,mean_w=950,
                          gpu_wh=8,peak_mib=50000,max_c=70,busy_samples=100,gen5x16_busy=100)
    return rows


class TestQkCompare(unittest.TestCase):
    def test_tied_config_and_modes(self):
        plan,cfg = fixture()
        self.assertEqual(study.settings(plan,cfg),ORDER)
        self.assertEqual(study.settings(dict(plan,variants=[BASE,TEST]),cfg),ORDER)
        for update in [dict(gpu_group='numa1'),dict(precision_study=True),dict(compile_study=True),
                       dict(qk_study=False),dict(order='0,1,3,4'),dict(cmd=['other'])]:
            with patch.dict(cfg[TEST],update), self.assertRaises(ValueError):
                study.settings(plan,cfg)
        for c in cfg.values():
            c['cmd'].append('--diffusion-quantization-config={}')
        with self.assertRaisesRegex(ValueError,'baseline'):
            study.settings(plan,cfg)

    def test_each_request_receives_exactly_four_receipts(self):
        raw = log(TEST)
        self.assertEqual(study.evidence(raw,WORKERS,TEST),1000)
        self.assertEqual(study.evidence(log(BASE),WORKERS,BASE),0)
        for wrong in [raw.replace('pid=40 calls=','pid=41 calls=',1), raw.replace('19904','19905',1),
                      raw.replace('calls=400','calls=600',1), raw.rsplit('\n',1)[0],raw+'\n'+raw.splitlines()[-1]]:
            with self.assertRaisesRegex(ValueError,'receipts'):
                study.evidence(wrong,WORKERS,TEST)
        with self.assertRaises(ValueError):
            study.evidence(raw,WORKERS,BASE)

    def test_interleaved_worker_newlines(self):
        raw = log(TEST).replace('19904\nE6_QK ', '19904E6_QK ')
        self.assertIn('19904E6_QK ', raw)
        self.assertEqual(study.evidence(raw,WORKERS,TEST),1000)
        for broken in ('19904xE6_QK ', '199043E6_QK ', '19904E6_QK E6_QK '):
            with self.assertRaisesRegex(ValueError,'receipts'):
                study.evidence(raw.replace('19904E6_QK ',broken,1),WORKERS,TEST)

    def test_tp1_sp2_only_with_encoder_offloaded(self):
        plan,cfg = fixture(True)
        self.assertEqual(study.settings(plan,cfg),'3,4')
        for c in cfg.values():
            c['cmd'][-1]='{"mode":"layer","components":["transformer"]}'
        with self.assertRaisesRegex(ValueError,'offload'):
            study.settings(plan,cfg)

    def test_paired_ms_and_private_page(self):
        for pair in (True,False):
            with self.subTest(pair=pair):
                self.check_report(pair)

    def check_report(self,pair):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        plan,cfg = fixture(pair)
        (root/'plan.json').write_text(json.dumps(plan))
        workers = WORKERS[1::2] if pair else WORKERS
        ranks = dict(workers=workers,order=[w['index'] for w in workers])
        env = dict.fromkeys(study.single.audit.ALLOW)
        env.update(CUDA_VISIBLE_DEVICES=plan['orders']['A'],CUDA_DEVICE_ORDER='PCI_BUS_ID')
        audit = dict(workers=[dict(gpu=w['index'],pid=w['pid'],env=env) for w in workers])
        for name in (BASE, TEST):
            folder = root/name
            folder.mkdir()
            for key,value in [('config',cfg[name]),('rank',ranks),('audit',audit)]:
                (folder/f'{key}.json').write_text(json.dumps(value))
            (folder/'server.log').write_text(log(name,workers))
        with (patch.object(study.rank_check,'check_directory',return_value=ranks) as rank_check,
              patch.object(qk_overlay,'verify',side_effect=['qk','base']),
              patch.object(study.single,'inspect',side_effect=clips),
              patch.object(study.single.quality,'compare')):
            result = study.analyze(root)
            self.assertEqual(rank_check.call_args.kwargs['tp_size'],1 if pair else 2)
        self.assertEqual(sum(result['file_equal'].values()),5)
        self.assertEqual(result['totals']['api_s']['saved'],-.06)
        self.assertEqual(result['totals']['engine_s']['saved'],0)
        self.assertEqual(result['totals']['stage0_ms']['saved'],8.4)
        self.assertEqual(result['totals']['outside_stage0_ms']['saved'],-68.4)
        table = study.public_csv(result)
        rows = list(csv.DictReader(StringIO(table)))
        self.assertEqual(len(rows),3)
        self.assertEqual(rows[0]['stage0_ms_saved'],'2.8')
        (root/'qk.csv').write_text(table)
        (root/'qk.json').write_text(json.dumps(result))
        study.gallery.build_protocol(root,qk=True)
        page = (root/'compare.html').read_text()
        for text in ['"series":"E6"','download="qk.csv"','+8.4 ms','-60.0 ms','5 对 MP4','双卡' if pair else '四卡']:
            self.assertIn(text,page)
        for text in ['private-','GPU-','bus-','{{cards}}','BF16 与在线 FP8']:
            self.assertNotIn(text,table+page)
        (root/TEST/'bowl/h3.mp4').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            study.gallery.build_protocol(root,qk=True)


if __name__ == '__main__':
    unittest.main()
