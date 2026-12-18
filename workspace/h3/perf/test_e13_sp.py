"""CPU verification of optional request-scoped Ulysses routing and cancellation."""
from concurrent.futures import CancelledError
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import e13_overlay
import e13_sp as sp

POLICY = {'first':7, 'transport':'ce', 'valid':[39777,39804]}
TP = {19904:dict(chunks=4, reuse=True, median_ms=36., baseline_ms=54.)}
CONTEXT = dict(task='fl2va', num_outputs=1, num_steps=4)


def service(folder, enabled=True):
    folder.mkdir(exist_ok=True)
    (folder/'policy.json').write_text(json.dumps(TP))
    if enabled:
        (folder/'sp.json').write_text(json.dumps(POLICY))
    return e13_overlay.files(folder)


class PolicyTest(unittest.TestCase):
    def test_unqualified_config_rejected(self):
        for n in sp.SPLITS:
            self.assertEqual(sp.policy_first(dict(POLICY,first=n)),n)
        for change in [{'first':7.}, {'first':True}, {'first':1}, {'first':14},
                       {'transport':'other'}, {'valid':[39777,39804.]}, {'extra':True}, {'valid':[39777]}]:
            with self.assertRaises(ValueError):
                sp.policy_first(dict(POLICY, **change))

    def test_consensus(self):
        a = [101,202,19904,39777,7]
        self.assertEqual(sp.agree([a]*4),7)
        for other in (3,14):
            self.assertEqual(sp.agree([a]*3+[[*a[:4],other]]),14)
        for invalid in ([0], [1,202,19904,39777,7], [101,202,19904,39804,7],
                        [101,202,12128,24223,7], [101,202,19904,39777,5]):
            with self.assertRaises(ValueError):
                sp.agree([a]*3+[invalid])
        # Never use CE on a length outside the whole-video gate.
        for n, valid in ((19904,39776),(12128,24220),(7840,15669)):
            self.assertEqual(sp.agree([[101,202,n,valid,7]]*4),14)

    def test_opt_in_only(self):
        if not (e13_overlay.base.LIB/'vllm_omni').is_dir():
            self.skipTest('pinned H3 package unavailable')
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/'A-service'
            base = service(folder,enabled=False)
            self.assertNotIn('e13_sp.py', base)
            opt = service(folder)
            self.assertEqual(set(opt)-set(base),{'e13_sp.py','e12_ce.py','e12_sp.py'})
            self.assertIn(b'self.attn._e13_sp_layer = self.layer_index',opt['minimax_h3_blocks.py'])
            self.assertIn(b'FIRST = 7',opt['e13_sp.py'])
            self.assertNotIn(b'_e9_calls',opt['minimax_h3_blocks.py'])
            self.assertEqual(opt['pipeline_minimax_h3.py'],base['pipeline_minimax_h3.py'])
            with self.assertRaises(ValueError):
                sp.enhance(folder,opt)
            (folder/'sp.json').write_text('{"first":7,"first":4,"valid":[39777,39804],"transport":"ce"}')
            with self.assertRaises(ValueError):
                e13_overlay.files(folder)
            (folder/'sp.json').unlink()
            self.assertEqual(base,e13_overlay.files(folder))

    def test_worker_receipts(self):
        for n,valid,first,transport in [(19904,39777,7,'ce'),(19904,39804,7,'ce'),
                                        (19904,39799,14,'native'),(7840,15670,14,'native')]:
            rid='41ff03a21bfc0051'
            msg=''.join(f'E13_SP pid={p} rid={rid} tokens={n} valid={valid} first={first} transport={transport}'
                        for p in range(4))
            decision=dict(rid=rid,tokens_per_rank=n)
            info=sp.receipts(msg,range(4),decision,POLICY)
            self.assertEqual(info,dict(sp_valid=valid,sp_first=first,sp_transport=transport))
            for invalid in (msg+msg,msg.replace(rid,'0'*16,1),msg.replace('pid=2','pid=1'),
                            msg.replace(transport,'x'),msg.replace(f'first={first}','first=3')):
                with self.assertRaises(ValueError):
                    sp.receipts(invalid,range(4),decision,POLICY)


class ScopedTest(unittest.TestCase):
    def setUp(self):
        if not (e13_overlay.base.LIB/'vllm_omni').is_dir():
            self.skipTest('pinned H3 package unavailable')
        tmp = self.enterContext(TemporaryDirectory())
        payload = service(Path(tmp)/'A-service')
        self.runtime = runtime = ModuleType('e13_runtime')
        self.ce = MagicMock()
        self.enterContext(patch.dict(sys.modules,{'e13_runtime':runtime,'e12_ce':self.ce}))
        code = payload['e13_runtime.py'].decode().removesuffix(e13_overlay.base.RECEIPT)
        exec(code,vars(runtime))
        self.log = self.enterContext(patch.object(runtime,'_record'))
        self.enterContext(patch.object(runtime,'run',return_value='ok'))
        self.enterContext(patch.object(runtime,'_decide',return_value=(1,False,False)))
        self.enterContext(patch.object(sp,'FIRST',7))
        self.vote = self.enterContext(patch.object(sp,'_vote',side_effect=lambda rid,n,v,h,device:h))
        group = object()
        self.enterContext(patch.object(sp,'_eligible_group',side_effect=lambda l,x,m,v,d:group
                                      if d and v in sp.VALID and x[0].shape[1]==19904 else None))
        self.native = MagicMock()

    def block(self,index,n=19904,valid=39777):
        target = SimpleNamespace(_e13_sp_layer=index, _prefix=f'blocks.{index}.attn',
                                 attention=self.native,softmax_scale=128**-0.5)
        q = MagicMock(shape=(n,28,128),device='cpu',dtype='bf16')
        q.unsqueeze.return_value = SimpleNamespace(shape=(1,n,28,128),device='cpu',dtype='bf16',
                                                   squeeze=lambda axis:'out')
        self.native.return_value = self.ce.attention.return_value = q.unsqueeze.return_value
        self.assertEqual(sp.forward(target,q,q,q,None,valid,True),'out')
        q.__len__.return_value = n
        self.runtime.dispatch(index,q,None,None,None,None,None)

    def test_cancellation_mixed_inputs_and_recovery(self):
        batch = SimpleNamespace(num_reqs=1, request_id='first')
        with self.assertRaises(CancelledError), self.runtime.request_scope(batch):
            self.runtime.bind(CONTEXT,50)
            self.block(0)
            raise CancelledError()
        with self.assertRaises(RuntimeError):
            self.runtime.current()
        for i,(n,valid) in enumerate([(12128,24225),(19904,39780),(19904,39804)]):
            batch.request_id = f'new-{i}'
            with self.runtime.request_scope(batch):
                self.runtime.bind(CONTEXT,50)
                for step in range(4):
                    for layer in range(50):
                        self.block(layer,n,valid)
        self.assertEqual(self.ce.attention.call_count,201)
        self.assertEqual(self.native.call_count,400)
        self.assertEqual(self.vote.call_count,4)
        choices = [args[2].split('transport=')[-1] for args,_ in self.log.call_args_list if args[0]=='SP']
        self.assertEqual(choices,['ce','native','native','ce'])

    def test_no_missing_or_mid_request_switch(self):
        batch = SimpleNamespace(num_reqs=1, request_id='fresh')
        with self.assertRaisesRegex(RuntimeError,'did not advance'), self.runtime.request_scope(batch):
            self.runtime.bind(CONTEXT,50)
            self.runtime.dispatch(0,range(19904),None,None,None,None,None)
        with self.assertRaisesRegex(RuntimeError,'shape changed'), self.runtime.request_scope(batch):
            self.runtime.bind(CONTEXT,50)
            self.block(0)
            self.block(1,19904,39804)
        self.assertEqual(self.vote.call_count,1)
        self.assertEqual(self.ce.attention.call_count,1)
