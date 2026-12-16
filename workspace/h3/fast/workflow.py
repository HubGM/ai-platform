import json
from pathlib import Path
root=Path(__file__).resolve().parents[3]
work=root/'workspace/comfy'
job=json.loads((work/'01-api.json').read_text())
p=job['prompt']
graph=job['extra_data']['extra_pnginfo']['workflow']
nodes={n['id']:n for n in graph['nodes']}
p['1']['inputs']['num_inference_steps']=4
nodes[1]['widgets_values'][1]=4
nodes[1].update(title='采样 · 固定 4 步，可改种子',pos=[0,224],size=[344,264])
nodes[2].update(pos=[0,550],size=[344,262],title='原生声音 · 保持默认参数')
nodes[3].update(pos=[430,0],title='11 FastH3 · 仅文生有声视频')
nodes[4].update(pos=[960,0],size=[504,365])
deploy=dict(url=p['3']['inputs']['url'],model='FastH3',variant='Preview',enabled=True)
p['5']=dict(class_type='VLLMOmniFastH3Deployment',inputs=deploy)
p['3']['inputs']['fast_h3']=['5',0]
slot=next(i for i,f in enumerate(nodes[3]['inputs']) if f['name']=='fast_h3')
nodes[3]['inputs'][slot]['link']=4
node=dict(id=5,type='VLLMOmniFastH3Deployment',title='FastH3 Preview · 保持开启',pos=[0,0],size=[344,164],order=0,mode=0,flags={},
          inputs=[dict(name=k,type=t,widget={'name':k},link=None) for k,t in zip(deploy,('STRING','STRING','COMBO','BOOLEAN'))],
          outputs=[dict(name='deployment',type='FASTH3_DEPLOYMENT',links=[4],slot_index=0)],
          properties={'Node name for S&R':'VLLMOmniFastH3Deployment'},widgets_values=list(deploy.values()))
graph['nodes'].insert(0,node)
for i,n in enumerate(graph['nodes']):n['order']=i
graph['links'].append([4,5,0,3,slot,'FASTH3_DEPLOYMENT'])
graph.update(last_link_id=4,last_node_id=5)
graph['extra']['ds']=dict(scale=.77,offset=[145,148])
for path,obj in [(work/'11-api.json',job),(root/'tmp/fast/11 FastH3 四步文生有声视频.json',graph)]:path.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
