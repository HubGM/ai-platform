"""Repeat acceptance with fixed identifiers. Only use on the personal queue."""
import sys,json,time,re
from pathlib import Path
root=Path.cwd()
sys.path.insert(0,str(root/'tmp/comfy'))
from check import call
number,trial,source=sys.argv[1:4]
assert number in ('36','37') and re.fullmatch(number+'-[a-z0-9]+',trial)
base=root/'logs/comfy/accept-h3'
job=json.loads((root/f'workspace/comfy/{number}-api.json').read_text())
inputs=job['prompt']['2']['inputs']
if number=='37':
    inputs['report']=source
    if len(sys.argv)>4:
        inputs.update(shot=int(sys.argv[4]),motion=sys.argv[5],seed_delta=int(sys.argv[6]))
else:
    inputs['film']=source
graph=job['extra_data']['extra_pnginfo']['workflow']
graph['nodes'][0]['widgets_values']=list(inputs.values())
assert not any(call('/api/queue').values())
with (base/(trial+'.submit.json')).open('x') as out:
    ticket=call('/api/prompt',job)
    json.dump(ticket,out)
    print(ticket,flush=True)
key=ticket['prompt_id']
for _ in range(1250):
    hist=call('/api/history/'+key)
    if key in hist:
        item=hist[key]
        (base/(trial+'.history.json')).write_text(json.dumps(item,ensure_ascii=False,indent=2))
        if item['status']['status_str']!='success':
            raise RuntimeError(str(item['status']['messages'][-1])[:1200])
        print(item['outputs']['2' if number=='36' else '4']['images'][0]['subfolder'])
        break
    time.sleep(2)
else:
    raise TimeoutError(key)
