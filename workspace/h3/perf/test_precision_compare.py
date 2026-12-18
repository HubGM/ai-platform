"""E4 offline validation tests with synthetic receipts, timings and clip bytes."""
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import precision_compare as study
import telemetry

BASE, TEST = study.BASE, study.TEST
WORKERS = [dict(pid=40+i,index=g,uuid=f'GPU-{g}',pci_bus_id=f'bus-{g}') for i,g in enumerate([3,4])]
PREFIX = [f'(DiffusionWorker_TP{i} pid={40+i}) INFO ' for i in range(2)]
TURBO = [p+'task=fl2v, 4 denoiser forwards (5 sigma points), rank=128 alpha=8,' for p in PREFIX]
DEFAULT = [p+'MiniMax H3 AdaLN weights remain on CPU' for p in PREFIX]
ONLINE = ["Per-component quantization: {'transformer': 'fp8'}",
          PREFIX[0]+'Selected CutlassFP8ScaledMMLinearKernel for Fp8PerTensorOnlineLinearMethod']
ONLINE += [p+'Stream-offloaded 208 online-quantized layers to CPU during weight loading' for p in PREFIX]


def fixture(group='pair34'):
    pair = group == 'pair34'
    n = '2' if pair else '4'
    cmd = ['numactl','--cpunodebind=0','--membind=0','vllm','serve','FL2VA','--omni',
           '--num-gpus',n,'--tensor-parallel-size','2','--usp','1' if pair else '2','--ring','1',
           '--task-type','fl2va','--lora-backend','peft','--lora-path','adapter','--text-encoder-tp-size',n,
           '--vae-patch-parallel-size',n,'--diffusion-attention-backend','CUDNN_ATTN']
    if pair:
        cmd += ['--diffusion-offload-config','{"mode":"layer","components":["text_encoder"]}']
    order = '3,4' if pair else '0,3,1,4'
    plan = dict(precision_study=True,variants=[TEST,BASE],orders={'A':order},gpu_group=group,warmups=2,measured=3)
    configs = {name:dict(variant=name,cmd=cmd.copy(),gpu_group=group,policy='default',order=order,
                         precision_study=True,start_epoch=1000*i,ready_epoch=1000*i+10,ready_s=10)
               for i,name in enumerate(plan['variants'])}
    configs[TEST]['cmd'] += [study.QUANT,json.dumps(study.FP8)]
    return plan,configs


def samples(folder, order):
    records = {}
    for i,shot in enumerate(study.SHOTS,1):
        base = folder.name == BASE
        seq = i if not base or i <= 2 else 8-i
        start = 100*seq + (1000 if base else 0)
        seconds = 70 if i <= 2 else 40 if base else 36
        data = (folder.name+shot).encode()
        (folder/shot).mkdir()
        (folder/shot/'h3.mp4').write_bytes(data)
        sha = hashlib.sha256(data).hexdigest()
        media = dict(ok=True,issues=[],sha256=sha,request_sha256=shot,audio=dict(rms_dbfs=-32 if base else -34))
        if not base:
            media['vs_default'] = dict(reference_sha256=hashlib.sha256((BASE+shot).encode()).hexdigest(),
                request_equal=True,file_equal=False,video_equal=False,audio_equal=False,
                ssim_mean=.93,ssim_min=.86,ssim_frames=124,ssim_min_frame=119)
        records[shot] = dict(shot=shot,variant=folder.name,seq=seq,seed=i,warmup=i<=2,sha256=sha,
                             job='private-'+folder.name+shot,media=media,start_epoch=start,end_epoch=start+seconds,
                             api_s=seconds,engine_s=seconds-1,encode_s=.5,mean_w=450,gpu_wh=5,peak_mib=50000,
                             max_c=65,busy_samples=100,gen5x16_busy=100)
    return records


class TestPrecision(unittest.TestCase):
    def test_loading_peak_counts_before_first_request(self):
        cfg = dict(start_epoch=0,ready_epoch=2)
        batch = dict(warm1={'end_epoch':3},bowl={'end_epoch':4})
        series = {3:[(0,5),(1,105),(2,60),(3,70)],4:[(0,5),(1,60),(2,60),(3,120)]}
        self.assertEqual(study.launch_stats(series,cfg,batch),
                         dict(loading_peak_mib=105,session_peak_mib=120,
                              launch_to_first_download_s=3,launch_to_fifth_download_s=4))
        with self.assertRaisesRegex(ValueError,'telemetry gap'):
            study.launch_stats(series,dict(start_epoch=-3,ready_epoch=2),batch)

    def test_settings(self):
        for group,order in [('pair34','3,4'),('numa0','0,3,1,4')]:
            plan,cfg = fixture(group)
            self.assertEqual(study.settings(plan,cfg),order)
            self.assertEqual(study.settings(dict(plan,variants=[BASE,TEST]),cfg),order)
            for change in [dict(cmd=cfg[BASE]['cmd']),dict(compile_study=True),dict(trace=True),
                           dict(nccl_override={'NCCL_PROTO':'LL'}),dict(order='4,3')]:
                with patch.dict(cfg[TEST],change), self.assertRaises(ValueError):
                    study.settings(plan,cfg)
            cfg[TEST]['cmd'][-1] = '{"vae":{"method":"fp8"}}'
            with self.assertRaisesRegex(ValueError,'transformer'):
                study.settings(plan,cfg)

    def test_kernel_and_adapter_evidence(self):
        receipt = study.evidence(TURBO+ONLINE,WORKERS,TEST)
        self.assertEqual(receipt['fp8_kernels'],['CutlassFP8ScaledMMLinearKernel'])
        self.assertEqual(receipt['streamed_quant_layers'],[208,208])
        self.assertEqual(study.evidence(TURBO+DEFAULT,WORKERS,BASE)['cpu_adaln_workers'],2)
        for lines in [TURBO+ONLINE[:1],TURBO+ONLINE[:-1],TURBO+ONLINE+DEFAULT,TURBO[:1]+ONLINE,
                      TURBO+[ONLINE[0].replace('transformer','vae'),ONLINE[1]]]:
            with self.assertRaises(ValueError):
                study.evidence(lines,WORKERS,TEST)
        with self.assertRaises(ValueError):
            study.evidence(TURBO+DEFAULT+ONLINE,WORKERS,BASE)

    def test_explicit_two_card_telemetry(self):
        with TemporaryDirectory() as name:
            path = Path(name)/'telemetry.csv'
            path.write_text('timestamp,index,memory.used,utilization.gpu,power.draw,temperature.gpu,'
                            'clocks.current.sm,pcie.link.gen.current,pcie.link.width.current\n' +
                            ''.join(f'2026/12/18 07:00:00.001,{gpu},100,77,220,45,2000,5,16\n' for gpu in [3,4]))
            self.assertEqual(set(telemetry.read(path,[3,4])),{3,4})
            for order in [(3,), (3,3,4,4), (3,5), (0,3,1,4)]:
                with self.assertRaises(ValueError):
                    telemetry.read(path,order)

    def test_private_report_and_public_table(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        plan,cfg = fixture()
        (root/'plan.json').write_text(json.dumps(plan))
        ranks = dict(workers=WORKERS,order=[3,4])
        env = dict.fromkeys(study.single.audit.ALLOW)
        env.update(CUDA_VISIBLE_DEVICES='3,4',CUDA_DEVICE_ORDER='PCI_BUS_ID')
        observed = [dict(gpu=w['index'],pid=w['pid'],env=env) for w in WORKERS]
        for name in (BASE,TEST):
            folder = root/name
            folder.mkdir()
            (folder/'config.json').write_text(json.dumps(cfg[name]))
            (folder/'rank.json').write_text(json.dumps(ranks))
            (folder/'audit.json').write_text(json.dumps(dict(workers=observed)))
            (folder/'server.log').write_text('\n'.join(TURBO+(DEFAULT if name == BASE else ONLINE)))
        with (patch.object(study.rank_check,'check_directory',return_value=ranks),
              patch.object(study.single,'inspect',side_effect=samples),
              patch.object(study.telemetry,'read',side_effect=[
                  {g:[(start+i,44000) for i in range(11)] for g in (3,4)} for start in (0,1000)]),
              patch.object(study.single.quality,'compare')):
            result = study.analyze(root)
        self.assertEqual(len(list(csv.DictReader(StringIO(study.startup_csv(result))))),2)
        self.assertEqual(result['totals']['api_s']['saved_pct'],10)
        self.assertEqual(result['totals']['api_s']['test'],108)
        table = study.public_csv(result)
        rows = list(csv.DictReader(StringIO(table)))
        self.assertEqual(len(rows),3)
        self.assertEqual(rows[0]['audio_delta_db'],'-2')
        self.assertEqual(rows[0]['ssim_min_frame'],'119')
        (root/'startup.csv').write_text(study.startup_csv(result))
        (root/'precision.csv').write_text(table)
        (root/'precision.json').write_text(json.dumps(result))
        study.gallery.build_protocol(root,precision=True)
        page = (root/'compare.html').read_text()
        for token in ('双卡','RTX PRO 5000 × 2','BF16 与在线 FP8','download="precision.csv"','"series":"E4"',
                      '"to_first_s":170','"to_fifth_s":536','download="startup.csv"'):
            self.assertIn(token,page)
        for token in ('四卡','{{cards}}','private-','GPU-','bus-'):
            self.assertNotIn(token,page+table)


if __name__ == '__main__':
    unittest.main()
