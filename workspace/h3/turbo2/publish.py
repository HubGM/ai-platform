from ready import *
sys.path.insert(0,str(root/'tmp/comfy'))
from check import call,parse
folder=root/'workspace/comfy/user/default/workflows'
staged=sorted((root/'tmp/turbo2/workflows').glob('1[56789] *.json'))
assert len(staged)==5
for k in adapters:check(k)
for i in ('15','16','17','15q','16q','17q','18','19'):
    assert json.loads((log/f'{i}.checked.json').read_text())['index']==i
for f in staged:
    dst=folder/f.name
    if dst.exists():assert f.read_bytes()==dst.read_bytes()
    else:
        with dst.open('xb') as out:out.write(f.read_bytes())
names=call('/api/userdata?dir=workflows&recurse=true')
print(len(names),'workflows')
for f in staged:
    assert f.name in names
    val=call('/api/userdata/'+parse.quote('workflows/'+f.name,safe=''))
    if isinstance(val,bytes):val=json.loads(val)
    assert val==json.loads(f.read_text())
    print(f.name,'OK')
