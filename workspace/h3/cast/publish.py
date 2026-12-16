"""Publish verified, immutable templates. Leave any personal changes intact."""
from pathlib import Path
from build import root, read, checks, here, out
import json,sys
sys.path.insert(0,str(root/'tmp/comfy'))
from check import call,parse
work=root/'workspace/comfy'
target=work/'user/default/workflows'
assert (work/'ComfyUI-0.48.0/custom_nodes/h3_storyboard/cast.py').read_bytes()==(here/'cast.py').read_bytes()
jobs=[]
for key in ['26','27']:
    metric=checks(key)
    src,=(root/'tmp/longform/workflows').glob(key+' H3 *.json')
    assert read(src)==read(Path(metric['folder'])/'workflow.json')
    dst=target/src.name
    if dst.exists():assert src.read_bytes()==dst.read_bytes()
    jobs.append((src,dst))
for src,dst in jobs:
    if not dst.exists():
        with dst.open('xb') as f:f.write(src.read_bytes())
    assert dst.name in call('/api/userdata?dir=workflows&recurse=true')
    val=call('/api/userdata/'+parse.quote('workflows/'+dst.name,safe=''))
    if isinstance(val,bytes):val=json.loads(val)
    assert val==read(src)
    print('OK',dst.name)
