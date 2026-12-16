from pathlib import Path
import json,sys
root=Path.cwd()
sys.path.insert(0,str(root/'tmp/comfy'))
from check import call,parse
def load(file):return json.loads(file.read_text())
def publish(k,trial):
    source,=(root/'tmp/longform/workflows').glob(k+' H3 *.json')
    template=load(root/f'workspace/comfy/{k}-api.json')
    job=load(root/f'logs/comfy/accept-h3/{trial}.history.json')
    assert job['status']['status_str']=='success'
    folder=root/'outputs/h3/comfyui'/job['outputs']['2']['images'][0]['subfolder']
    assert load(source)==template['extra_data']['extra_pnginfo']['workflow']
    assert job['prompt'][2]==template['prompt']
    assert (folder/'review.html').is_file() and (folder/'details.csv').is_file()
    assert job['outputs']['7']['text'][0].endswith(str(folder/'review.html'))
    for f in job['outputs']['2']['images']:
        q={key:f[key] for key in ('type','filename','subfolder')}
        assert call('/api/view?'+parse.urlencode(q))==(folder/f['filename']).read_bytes()
    dst=root/'workspace/comfy/user/default/workflows'/source.name
    if not dst.exists():
        with dst.open('xb') as f:f.write(source.read_bytes())
    assert dst.read_bytes()==source.read_bytes()
    assert source.name in call('/api/userdata?dir=workflows&recurse=true')
    direct=call('/api/userdata/'+parse.quote('workflows/'+source.name,safe=''))
    assert (json.loads(direct) if isinstance(direct,bytes) else direct)==load(source)
    print('Published',source.name)
for k in ('34','35'):publish(k,k)
