import sys,json,ast
from pathlib import Path
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'tmp/comfy'))
from check import call,parse
folder=root/'workspace/comfy/user/default/workflows'
log=root/'logs/h3/longform'
for i in sys.argv[1:]:
    assert i in ('20','21','22','23','24','25')
    f,=(root/'tmp/longform/workflows').glob(i+' *.json')
    for key in ([i] if i!='22' else ['22','22b']):
        test=log/f"{key}.{'framing' if i=='22' else 'metrics'}.json"
        assert json.loads(test.read_text())['workflow']==key
        results=[ast.literal_eval(l.split(' ',1)[1]) for l in (log/f'{key}.playback').read_text().splitlines() if l.startswith('h3')]
        assert len(results)==2 and all(r['status']=='ended' and r['audioPeak']>.001 for r in results)
    dst=folder/f.name
    if dst.exists():assert f.read_bytes()==dst.read_bytes()
    else:
        with dst.open('xb') as out:out.write(f.read_bytes())
    names=call('/api/userdata?dir=workflows&recurse=true')
    assert f.name in names
    val=call('/api/userdata/'+parse.quote('workflows/'+f.name,safe=''))
    if isinstance(val,bytes):val=json.loads(val)
    assert val==json.loads(f.read_text())
    print(f.name,'OK',len(names))
