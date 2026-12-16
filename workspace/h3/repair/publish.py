from pathlib import Path
import json,sys
root=Path.cwd()
sys.path.insert(0,str(root/'tmp/comfy'))
from check import call,parse
def read(f):
    return json.loads(f.read_text())
for k in ('38','39','40'):
    file,=(root/'tmp/longform/workflows').glob(k+' H3 *.json')
    template=read(root/f'workspace/comfy/{k}-api.json')
    assert read(file)==template['extra_data']['extra_pnginfo']['workflow']
    browser=read(root/f'logs/comfy/{k}-browser.json')
    history=read(root/f'logs/comfy/accept-h3/{k}.history.json')
    assert history['status']['status_str']=='success'
    assert history['prompt'][2]==template['prompt']
    for idx,node in template['prompt'].items():
        assert all(browser[idx][j]==node[j] for j in ('inputs','class_type'))
    folder=root/'outputs/h3/comfyui'
    for item in history['outputs']['2' if k=='40' else '4']['images']:
        url='/api/view?'+parse.urlencode({key:item[key] for key in ('type','filename','subfolder')})
        assert call(url)==(folder/item['subfolder']/item['filename']).read_bytes()
    dest=root/'workspace/comfy/user/default/workflows'/file.name
    if not dest.exists():
        with dest.open('xb') as fp:fp.write(file.read_bytes())
    assert dest.read_bytes()==file.read_bytes()
    assert file.name in call('/api/userdata?dir=workflows&recurse=true')
    blob=call('/api/userdata/'+parse.quote('workflows/'+file.name,safe=''))
    assert (json.loads(blob) if isinstance(blob,bytes) else blob)==read(file)
    print('Checked',file.name)
