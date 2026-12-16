from pathlib import Path
import json
def read(p):return json.loads(Path(p).read_text())
for k in ('34','35'):
    template=read(f'workspace/comfy/{k}-api.json')
    browser=read(f'logs/comfy/{k}-browser.json')
    assert set(browser)==set(template['prompt'])
    for id,node in template['prompt'].items():
        for attr in ('inputs','class_type'):assert browser[id][attr]==node[attr]
    print('Verified graph',k)
