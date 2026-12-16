from common import *
import ast
sys.path.insert(0,str(root/'tmp/comfy'))
from check import call,parse
for k in sys.argv[1:]:
    assert k in ('28','29')
    path,m=board(k)
    ref=read(root/f'workspace/comfy/{k}-api.json')
    check_api(k)
    assert read(path/'api.json')['prompt']==ref['prompt']
    if k=='29':
        metrics=read(out/'metrics.json')
        assert metrics['frames']==1440 and metrics['raw_clips']==12
        results=[ast.literal_eval(s.split(' ',1)[1]) for s in (logs/'29.playback').read_text().splitlines() if s.startswith('h3')]
        assert len(results)==2 and all(r['status']=='ended' and r['audioPeak']>.001 and abs(r['duration']-60)<.08 for r in results)
    else:
        for item in read(jobs/'28.history.json')['outputs']['2']['images']:
            q={j:item[j] for j in ('filename','subfolder','type')}
            assert call('/api/view?'+parse.urlencode(q))==(path/item['filename']).read_bytes()
    src,=(root/'tmp/longform/workflows').glob(k+' H3 *.json')
    assert read(src)==read(path/'workflow.json')
    dst=root/'workspace/comfy/user/default/workflows'/src.name
    if not dst.exists():
        with dst.open('xb') as f:f.write(src.read_bytes())
    assert dst.read_bytes()==src.read_bytes()
    assert src.name in call('/api/userdata?dir=workflows&recurse=true')
    value=call('/api/userdata/'+parse.quote('workflows/'+dst.name,safe=''))
    if isinstance(value,bytes):value=json.loads(value)
    assert value==read(src)
    print('OK',src.name)
