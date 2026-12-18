"""Fast tests, no CUDA imports, no model or network needed."""
import json
from pathlib import Path
import tempfile
import unittest

import client
import report
import telemetry
from rank_check import verify_ranks


class Harness(unittest.TestCase):
    def test_identical_wire_inputs(self):
        class Response:
            ok = True
            content = b'\0\0\0\x10ftyp'
            def json(self):
                return dict(id='video_job-123',status='completed')
        class Local:
            def __init__(self):
                self.submissions = []
            def post(self,url,**kwargs):
                self.submissions.append((kwargs['data'],kwargs['files']))
                return Response()
            def get(self,url,**kwargs):
                return Response()
            def delete(self,url,**kwargs):
                return Response()
        cases = [(n,n+'.png',b'image',n,i) for i,n in enumerate(report.SHOTS)]
        with tempfile.TemporaryDirectory() as name:
            parent = Path(name)
            records = {}
            for group,diagnose in [('A-default',False),('B-default',False),('A-LOC',True)]:
                local = Local()
                d = parent/group
                d.mkdir()
                (d/'server.log').touch()
                cmd = ['numactl','bind','mem','vllm','serve','model','--lora-path','turbo']
                if diagnose:
                    cmd.append('--enable-diffusion-pipeline-profiler')
                client.measure(d,local,'http://127.0.0.1:1/v1',dict(cmd=cmd,variant=group,diagnose=diagnose),cases)
                records[group] = local.submissions
                for fields,files in local.submissions:
                    self.assertIs(json.loads(fields['extra_params'])['latent_upscale'],False)
                    self.assertEqual(json.loads(fields['lora'])['local_path'],'turbo')
                    self.assertEqual(fields['num_inference_steps'],'4')
                    self.assertIn('input_reference',files)
            a,b = records['A-default'],records['B-default']
            self.assertEqual(a,b[:2]+b[2:][::-1])
            self.assertEqual(records['A-LOC'],[a[0],a[2]])

    def test_boundary_interpolation(self):
        data = [(i,2+i,100,100*i,55,2350,5,16) for i in range(5)]
        stats = telemetry.measure(data,.25,3.75)
        self.assertAlmostEqual(stats['mean_w'],200)
        self.assertAlmostEqual(stats['wh'],700/3600,places=5)
        self.assertEqual(stats['gen5x16_busy'],3)
        self.assertEqual(stats['peak_mib'],5)
        with self.assertRaises(ValueError):
            telemetry.measure(data,-.1,3.)
        with self.assertRaises(ValueError):
            telemetry.measure(data[0:1]+data[3:],0,4)

    def test_pair_by_scene(self):
        rows = [dict(variant=name,shot=shot,engine_s=v,api_s=v,gpu_wh=v)
                for name,scenes,speed in [('B-default',report.SCENES[::-1],.9),('A-default',report.SCENES,1.)]
                for shot in scenes for v in [(report.SCENES.index(shot)+1)*speed]]
        result = report.compare(rows)
        self.assertEqual([r['api_s_saved_pct'] for r in result],[10,10,10])

    def test_gpu_identity(self):
        logs, devices, pids = [],[],[]
        expected = [5,8,6,9]
        for i,gpu in enumerate(expected):
            sp,tp = divmod(i,2)
            pid = i+10
            group = [tp,tp+2]
            logs += [f'(DiffusionWorker pid={pid}) SP group details for rank {i}: sp_group={group}, ulysses_group={group}, ring_group=[{i}]',
                     f'(DiffusionWorker_SP{sp}_TP{tp} pid={pid}) Worker {i}: Initialization complete.']
            devices.append(f'{gpu}, GPU-{i}, 00000000:B{i}:00.0')
            pids.append(f'GPU-{i}, {pid}')
        ranks = verify_ranks(logs,devices,pids,expected)
        self.assertEqual(ranks['sp_groups'], [[5,6],[8,9]])
        with self.assertRaises(ValueError):
            verify_ranks(logs,devices,pids,[5,6,8,9])
        with self.assertRaises(ValueError):
            verify_ranks(logs,devices,pids[:-1],expected)

    def test_tp_pair_needs_explicit_order_and_singleton_sp(self):
        devices = ['3,GPU-a,41:00.0','4,GPU-b,42:00.0']
        pids = ['GPU-a,10','GPU-b,11']
        logs = []
        for rank in (0,1):
            logs += [f'(DiffusionWorker pid={10+rank}) SP group details for rank {rank}: '
                     f'sp_group=[{rank}], ulysses_group=[{rank}], ring_group=[{rank}]',
                     f'(DiffusionWorker_TP{rank} pid={10+rank}) Worker {rank}: Initialization complete.']
        ranks = verify_ranks(logs,devices,pids,'3,4')
        self.assertEqual(ranks['tp_groups'], [[3,4]])
        self.assertEqual(ranks['sp_groups'], [[3],[4]])
        for order in (None, '4,3', '0,3,1,4'):
            with self.assertRaises(ValueError):
                verify_ranks(logs,devices,pids,order)
        with self.assertRaises(ValueError):
            verify_ranks([logs[0].replace('[0]', '[0, 1]'),*logs[1:]],devices,pids,'3,4')


if __name__=='__main__':
    unittest.main()
