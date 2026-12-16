from pathlib import Path
import sys,json
from ready import root,check
sys.path.insert(0,str(root/'tmp/comfy'))
from check import call,parse
check()
target=root/'workspace/comfy/user/default/workflows'
staged=sorted((root/'tmp/turbo/workflows').glob('1[234] *.json'))
assert len(staged)==3
for f in staged:
    k=f.name[:2]
    result=json.loads((root/f'logs/comfy/accept-h3/{k}.acceptance.json').read_text())
    assert result['status']=='success'
    if k=='14':assert len(result['shots'])==3
    else:assert result['frames']['first']['conditioned']
    ref=json.loads((root/f'workspace/comfy/{k}-api.json').read_text())['extra_data']['extra_pnginfo']['workflow']
    assert ref==json.loads(f.read_text())
    dst=target/f.name
    if dst.exists():assert dst.read_bytes()==f.read_bytes()
    else:
        with dst.open('xb') as out: out.write(f.read_bytes())
names=call('/api/userdata?dir=workflows&recurse=true')
print(len(names),'workflows')
for f in staged:
    assert f.name in names
    value=call('/api/userdata/'+parse.quote('workflows/'+f.name,safe=''))
    if isinstance(value,bytes):value=json.loads(value)
    assert value==json.loads(f.read_text())
    print(f.name,'OK')
