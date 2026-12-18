"""E3 isolation and import checks using a tiny synthetic module, no GPU or model."""
from contextlib import redirect_stderr
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import compile_patch as study
import run


SOURCE = b"""def forward(self, reference_kv_state):
    return dict(
""" + study.BEFORE + b"""    )['reference_kv_layer_index']
"""


class TestCompilePatch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root/'original.py'
        self.source.write_bytes(SOURCE)
        self.enterContext(patch.multiple(study, SOURCE=self.source, PIN=hashlib.sha256(SOURCE).hexdigest()))

    def test_conditional_access(self):
        class Layer:
            reads = 0

            @property
            def layer_index(self):
                self.reads += 1
                return 17

        for name,expected in ((study.BASE,17),(study.GUARD,None)):
            obj = Layer()
            scope = {}
            code = study.source_for(name,SOURCE).removesuffix(study.RECEIPT)
            exec(code,scope)
            self.assertEqual(scope['forward'](obj,None),expected)
            self.assertEqual(obj.reads,int(name==study.BASE))
            for state in (False,{},object()):
                self.assertEqual(scope['forward'](obj,state),17)

    def test_unrecognized_or_changed_source(self):
        for name,data in [(study.GUARD,SOURCE+b'\n'),('B-guard',SOURCE)]:
            with self.assertRaises(ValueError):
                study.source_for(name,data)
        duplicate = SOURCE+SOURCE
        with patch.object(study,'PIN',hashlib.sha256(duplicate).hexdigest()), self.assertRaises(ValueError):
            study.source_for(study.GUARD,duplicate)

    def test_isolated_loader_and_worker_receipts(self):
        folder = self.root/study.GUARD
        folder.mkdir()
        env = {'TORCH_LOGS':'recompiles','TORCHDYNAMO_DISABLE':'1','PYTHONPATH':'unused',
               'CUDA_VISIBLE_DEVICES':'','HF_HUB_OFFLINE':'1','HOME':str(folder)}
        study.configure(folder,env)
        overlay = Path(env['PYTHONPATH'])
        self.assertEqual(overlay.parent,folder)
        self.assertNotIn('TORCH_LOGS',env)
        self.assertNotIn('TORCHDYNAMO_DISABLE',env)
        # Avoid loading any installed package, including vLLM-Omni's parent
        # initializers. Manually load the hook under -S in this tiny fixture.
        (overlay/Path(*study.MODULE.split('.')[:-1])).mkdir(parents=True)
        program = ('import sitecustomize\n'
                   f'from {study.MODULE} import forward\n'
                   'assert forward(object(),None) is None\n')
        pids = []
        for _ in range(4):
            with subprocess.Popen([sys.executable,'-B','-S','-c',program],cwd=folder,env=env) as proc:
                self.assertEqual(proc.wait(timeout=15),0)
                pids.append(proc.pid)
        (folder/'rank.json').write_text(json.dumps({'workers':[{'pid':p} for p in pids]}))
        digest = study.verify(folder)
        self.assertEqual(digest,hashlib.sha256(study.source_for(study.GUARD,SOURCE)).hexdigest())
        self.assertEqual(self.source.read_bytes(),SOURCE)
        (overlay/f'{pids[0]}.sha256').write_text('bad')
        with self.assertRaisesRegex(ValueError,'receipt'):
            study.verify(folder)
        (overlay/'minimax_h3_blocks.py').write_bytes(SOURCE)
        with self.assertRaisesRegex(ValueError,'source'):
            study.verify(folder)

    def test_exclusive_mode_and_explicit_devices(self):
        for flags in [[],['--gpu-group','numa0','--eager'],['--gpu-group','numa1','--protocol','buf1'],
                      ['--gpu-group','numa0','B-default'],['--gpu-group','numa0','--trace']]:
            with self.subTest(flags=flags), patch.object(sys,'argv',['run','--compile-study',*flags]), \
                    patch.object(run.os,'umask'),patch.object(run.client,'fixtures') as data, \
                    redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as failure:
                run.main()
            self.assertEqual(failure.exception.code,2)
            data.assert_not_called()

    def test_frame4_profile_routing(self):
        # Dry-run the actual shell controller with a stand-in adapter check.
        # No local service, adapter file, or persistent preference is needed.
        helper = self.root/'python'
        helper.write_text('#!/bin/sh\necho /test/adapter\n')
        helper.chmod(0o700)
        launch = study.ROOT/'workspace/h3/serve_fl2va_4gpu.sh'
        for group,mode,part,policy,guard,eager in (
            ('numa0','guard','FrameTurbo4','default',True,False),
            ('numa0','default','FrameTurbo4','default',False,False),
            ('numa1','guard','FrameTurbo4','default',False,False),
            ('numa0','eager','FrameTurbo4','default',False,False),
            ('numa1','eager','FrameTurbo4','default',False,True),
            ('pair89','guard','FrameTurbo4','default',False,False),
            ('pair34','guard','FrameTurbo4','default',False,False),
            ('numa0','guard','FL2VA','default',False,False),
            ('numa0','guard','Ref2VA','default',False,False),
            ('numa0','guard','FrameTurbo4','throughput',False,False),
        ):
            env = dict(PATH=f'{self.root}:/usr/bin:/bin', AI_PLATFORM_ROOT=str(study.ROOT),
                       H3_GPU_GROUP=group,H3_FRAME4_MODE=mode,H3_PARTITION=part,H3_NCCL_PROFILE=policy)
            with self.subTest(group=group,mode=mode,part=part,policy=policy):
                cmd = shlex.split(subprocess.check_output([launch],env=env,text=True).splitlines()[-1])
                self.assertEqual(str(study.ROOT/'workspace/h3/perf/compile_patch.py') in cmd,guard)
                self.assertEqual('--enforce-eager' in cmd,eager)
                self.assertEqual(cmd[cmd.index('--host')+1],'127.0.0.1')
                if group == 'pair34':
                    self.assertEqual(cmd[1:3],['--cpunodebind=0','--membind=0'])
                    self.assertEqual(cmd[cmd.index('--num-gpus')+1],'2')
                    self.assertEqual(cmd[cmd.index('--usp')+1],'1')
                    self.assertEqual(subprocess.run([launch,'--run'],env=env).returncode,2)

    def test_guard_refuses_wrong_service(self):
        with patch.dict(os.environ,H3_PARTITION='Ref2VA'),patch.object(os,'execvpe') as execute, \
                patch.object(os,'umask'), self.assertRaises(RuntimeError):
            study.launch_service([])
        execute.assert_not_called()
