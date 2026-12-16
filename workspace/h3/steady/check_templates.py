"""Offline regression checks. No ComfyUI server, network or GPU required."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json,runpy
root=Path(__file__).resolve().parents[3]
here=Path(__file__).resolve().parent
comfy=root/'workspace/comfy'
node=comfy/'ComfyUI-0.48.0/custom_nodes/h3_storyboard'
# Later camera registration is appended after the original node mappings.
assert (node/'__init__.py').read_bytes().startswith((here/'__init__.py').read_bytes())
for file in ('locked.py','longform.py'):
    assert (here/file).read_bytes()==(node/file).read_bytes(),file
with patch.dict('sys.modules',h3_local=SimpleNamespace(BASE='',REF_MODEL='',turbo2_lora=None)):
    old=runpy.run_path(str(here/'before/longform.py'))
    new=runpy.run_path(str(node/'longform.py'))
assert new['LongReference'].overlap==39 and new['ShortOverlap'].overlap==22
for t,n in [(30,6),(60,12)]:
    for text in ('one', '\n'.join(str(i) for i in range(n))):
        prev=old['plan'](t,'subject',text)
        assert prev==new['plan'](t,'subject',text)
        short=new['plan'](t,'subject',text,22)
        assert len(short['windows'])==n and short['prompts']==prev['prompts']
        assert [w['start'] for w in short['windows']]==list(range(0,119*n,119))
        assert short['windows'][-1]['end']==prev['aligned']
        assert all(w['hidden']==22 for w in short['windows'][1:])
for args in [(40,'x','y'),(30,' ','y'),(30,'x','a\nb'),(60,'x',''),(30,'x','z',0)]:
    try:new['plan'](*args)
    except ValueError:pass
    else:raise AssertionError(args)
for k in range(20,26):
    stage,=(root/'tmp/longform/workflows').glob(f'{k} *.json')
    dest=comfy/'user/default/workflows'/stage.name
    if k<23 or dest.exists():
        assert json.loads(stage.read_bytes())==json.loads(dest.read_bytes()),dest
    if k>=23:
        api=json.loads((comfy/f'{k}-api.json').read_bytes())['prompt']
        assert api['3']['class_type']==('H3ShortOverlap' if k==25 else 'H3SingleView')
        assert (comfy/'input'/api['5']['inputs']['image']).is_file()
        args=api['3']['inputs']
        assert args['duration']==('60 秒' if k==24 else '30 秒')
        assert len(args['script'].splitlines())==6
        if k==23:base=args
        if k==24:assert args==dict(base,duration='60 秒')
print('OK 20–25 templates / previous continuation schedule / 22-frame schedule / invalid inputs')
