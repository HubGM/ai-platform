"""CPU-only trace control tests. All HTTP and GPU interactions are fakes."""
import asyncio
from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import client
import run
import trace_capture as capture


class Success:
    ok = True
    status_code = 200

    def json(self):
        return {'status':'SUCCESS'}


class Local:
    def __init__(self):
        self.calls = []

    def get(self,url,**kwargs):
        self.calls.append(('guard',url,kwargs['headers']))
        ret = Success()
        ret.status_code = 401
        return ret

    def post(self,url,**kwargs):
        self.calls.append(('control',url,kwargs['json']))
        return Success()


class CaptureTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.session = Local()
        self.server = 'http://127.0.0.1:18091'
        self.base = self.server + '/v1'

    def test_guard(self):
        app = AsyncMock()
        send = AsyncMock()
        with patch.dict(os.environ,{'VLLM_API_KEY':'unit-test'}):
            guard = capture.TraceGuard(app)
        for key in (b'',b'Bearer incorrect',b'Bearer unit-test'):
            request = dict(type='http',headers=[(b'authorization',key)],path='/start_profile')
            asyncio.run(guard(request,None,send))
        self.assertEqual(app.await_count,1)
        self.assertEqual(send.await_args_list[0].args[0]['status'],401)

    def test_config(self):
        cmd = []
        env = dict(PYTHONPATH='foreign',CUDA_LAUNCH_BLOCKING='1',
                   KINETO_CONFIG='x',VLLM_TORCH_PROFILER_DIR='foreign')
        capture.configure(self.folder,cmd,env)
        self.assertEqual(Path(env['PYTHONPATH']),self.folder/'middleware')
        self.assertEqual(set(env),{'PYTHONDONTWRITEBYTECODE','PYTHONPATH'})
        self.assertEqual(cmd[:3],['--middleware','h3_trace_guard.TraceGuard','--profiler-config'])
        config = json.loads(cmd[3])
        self.assertFalse(config['torch_profiler_use_gzip'])
        self.assertEqual(config['profiler'],'torch')
        self.assertEqual(Path(config['torch_profiler_dir']),self.folder/'traces')

    def test_controller(self):
        calls = self.session.calls
        def fake_fetch(session,base,fields,image):
            calls.append(('request',fields['seed']))
            import time
            start = time.time()
            return dict(id='video-123'),b'mp4',dict(api_s=0,start_epoch=start,end_epoch=start)
        (self.folder/'server.log').touch()
        meta = dict(trace=True, variant='A-default', diagnose=False,
                    cmd=['numactl','node','mem','vllm','serve','model','--lora-path','adapter'])
        inputs = [(name,name,b'image','prompt',seed) for name,seed in
                  [('warm1',1210),('warm2',1211),('bowl',1209),('keeper',24154)]]
        with patch.object(client,'fetch',side_effect=fake_fetch):
            client.measure(self.folder,self.session,self.base,meta,inputs)
        self.assertEqual(calls,[('guard',self.server+'/start_profile',{'Authorization':None}),
                                ('request','1210'),
                                ('control',self.server+'/start_profile',{'stages':[0],'profile_prefix':'h3hot'}),
                                ('request','1209'),
                                ('control',self.server+'/stop_profile',{'stages':[0]})])
        control = self.folder/'control'
        control.mkdir()
        (control/'server.log').touch()
        calls.clear()
        with patch.object(client,'fetch',side_effect=fake_fetch):
            client.measure(control,self.session,self.base,dict(meta,trace=False),inputs[:3:2])
        self.assertEqual(calls,[('request','1210'),('request','1209')])
        for shot in ('warm1','bowl'):
            self.assertEqual((self.folder/shot/'request.json').read_bytes(),
                             (control/shot/'request.json').read_bytes())

    def test_stops_after_failure(self):
        with self.assertRaisesRegex(ValueError,'mock failure'):
            with capture.profile(self.session,self.base,self.folder):
                raise ValueError('mock failure')
        self.assertEqual(self.session.calls[-1][1],self.server+'/stop_profile')
        self.assertIn('stopped',json.loads((self.folder/'trace_control.json').read_text()))

    def test_trace_integrity(self):
        d = self.folder
        (d/'warm1').mkdir()
        (d/'bowl').mkdir()
        (d/'warm1/timing.json').write_text('{"end_epoch":1}')
        (d/'bowl/timing.json').write_text('{"start_epoch":4,"end_epoch":5,"job":"video-abc"}')
        (d/'trace_control.json').write_text('{"start_requested":2,"started":3,"stop_requested":6,"stopped":7}')
        (d/'rank.json').write_text(json.dumps(dict(workers=[
            dict(rank=i,index=gpu) for i,gpu in enumerate([0,3,1,4])])))
        path = d/'traces/ts_h3hot'
        path.mkdir(parents=True)
        event = '{"traceEvents":[{"ph":"X", "cat":"kernel", "name":"sum","dur":1, "ts":3}]}'
        for i in range(3):
            (path/f'trace_rank{i}.json').write_text(event)
        with self.assertRaisesRegex(ValueError,'rank 3'):
            capture.verify(d)
        (path/'trace_rank3.json').write_text('{"traceEvents":[]}')
        with self.assertRaisesRegex(ValueError,'no CUDA kernel'):
            capture.verify(d)
        (path/'trace_rank3.json').write_text(event)
        capture.verify(d)
        self.assertTrue(json.loads((d/'capture.json').read_text())['ok'])

    def test_trace_only_options(self):
        for args in [['--gpu-group','numa0'],['--first-frame','/image.png'],
                     ['--trace','B-default'],['--trace','--diagnose'],['--trace','--control'],
                     ['--control','A-LOC'],['--control','--eager'],
                     ['--trace','--replay','a','--first-frame','/a.png']]:
            with patch.object(sys,'argv',['run.py',*args]),redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                run.main()
        self.assertIn('h3-0,1,3,4',run.lock_names('numa0'))
        self.assertIn('h3-8,9',run.lock_names('numa1'))
        self.assertEqual(run.GROUPS['numa0']['A'],'0,3,1,4')

    def test_numas_busy_before_server(self):
        for group, devices in [('numa0','0,1,3,4'),('numa1','5,6,8,9')]:
            folder = self.folder/group
            folder.mkdir()
            cmd = f"numactl --cpunodebind={group[-1]} --membind={group[-1]} vllm serve model --omni --host 127.0.0.1 --port 8091"
            with (patch.object(run.socket,'socket',MagicMock()),
                  patch.object(run.subprocess,'check_output',return_value=cmd) as prepared,
                  patch.object(run.subprocess,'run',side_effect=ValueError('busy')) as preflight,
                  patch.object(run.subprocess,'Popen') as server,
                  patch.dict(os.environ,{'NCCL_ALGO':'bad','NCCL_P2P_LEVEL':'bad'}),
                  self.assertRaisesRegex(ValueError,'busy')):
                run.run(folder,'A-default',[],False,False,True,group)
            env = prepared.call_args.kwargs['env']
            self.assertEqual(env['H3_GPU_GROUP'],group)
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'],run.GROUPS[group]['A'])
            self.assertFalse(any(k.startswith('NCCL_') for k in env))
            self.assertEqual(preflight.call_args.args[0][-2:],['--gpus',devices])
            server.assert_not_called()

    def test_precision_isolated_pair(self):
        self.assertNotIn('pair34',run.GROUPS)
        for args in [['--precision'], ['--precision','--trace','--gpu-group','pair34'],
                     ['--gpu-group','pair34','--control'], ['--gpu-group','pair34','--protocol','Tree'],
                     ['--precision','--gpu-group','pair34','A-LOC']]:
            with patch.object(sys,'argv',['run.py',*args]),redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                run.main()
        self.assertTrue(set(run.lock_names('numa0')) < set(run.lock_names('pair34')))
        for variant in ('A-default','A-fp8'):
            folder = self.folder/variant
            folder.mkdir()
            cmd = 'numactl --cpunodebind=0 --membind=0 vllm serve model --omni --host 127.0.0.1 --port 8091'
            with (patch.object(run.socket,'socket',MagicMock()),
                  patch.object(run.subprocess,'check_output',return_value=cmd),
                  patch.object(run.subprocess,'run') as preflight,
                  patch.object(run.subprocess,'Popen',side_effect=[MagicMock(),RuntimeError('no GPU')]) as launch,
                  self.assertRaisesRegex(RuntimeError,'no GPU')):
                run.run(folder,variant,[],False,False,group='pair34',precision=True)
            self.assertEqual(preflight.call_args.args[0][-2:],['--gpus','3,4'])
            self.assertEqual(launch.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'],'3,4')
            cfg = json.loads((folder/'config.json').read_text())
            self.assertEqual(cfg['cmd'],launch.call_args.args[0])
            self.assertTrue(cfg['precision_study'])
            options = ['--diffusion-quantization-config',run.FP8_CONFIG] if variant=='A-fp8' else []
            self.assertEqual(cfg['cmd'],cmd.replace('8091','18091').split()+options)

    @unittest.skipUnless(find_spec('PIL'),'run this test in envs/comfyui for PNG validation')
    def test_frame(self):
        from PIL import Image
        png = self.folder/'first.png'
        with self.assertRaises(ValueError):
            client.trace_inputs(Path('relative.png'))
        Image.new('RGB',(512,512)).save(png)
        with self.assertRaisesRegex(ValueError,'1344'):
            client.trace_inputs(png)
        Image.new('RGB',(1344,768)).save(png)
        requests = client.trace_inputs(png)
        self.assertEqual([(r[0],r[-1]) for r in requests],[('warm1',1210),('bowl',1209)])


if __name__=='__main__':
    unittest.main()
