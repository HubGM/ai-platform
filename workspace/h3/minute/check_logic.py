from common import *
import ast, threading, types, re
from unittest.mock import Mock,patch
source=(here/'story.py').read_text()
tree=ast.parse(source)
tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('prepare_board_gpu','rows','plan')]
exec(compile(tree,'story.py','exec'))
svc=types.SimpleNamespace(guard=threading.RLock(),active=0,child=None,_stop=Mock())
with patch.dict(sys.modules,h3_local=svc):
    prepare_board_gpu();svc._stop.assert_not_called()
    svc.child=Mock()
    svc.child.poll.return_value=0
    prepare_board_gpu();svc._stop.assert_not_called()
    svc.child.poll.return_value=None
    svc.active=1
    try:prepare_board_gpu()
    except RuntimeError:pass
    else:raise AssertionError('must protect active task')
    svc._stop.assert_not_called()
    svc.active=0
    prepare_board_gpu();svc._stop.assert_called_once()
p=plan('a','A\nB｜C｜D',4294967295)
assert p[0]['seeds']==[4294967295,0,1] and len(p[1]['prompts'])==3
for bad in ['','one|two','a||b','1\n2\n3\n4\n5']:
    try:plan('a',bad,0)
    except ValueError:pass
    else:raise AssertionError(bad)
print('OK board planning / invalid lines / no child / exited child / active workload / idle child')
