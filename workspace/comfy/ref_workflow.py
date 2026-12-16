"""Derive a Ref2VA workflow without changing the three FL2VA templates."""
from pathlib import Path
import json
here=Path(__file__).resolve().parent
d=json.loads((here/'02-api.json').read_text())
p=d['prompt']
graph=d['extra_data']['extra_pnginfo']['workflow']
n={a['id']:a for a in graph['nodes']}
name='04 H3 参考素材生视频'
model=str(here.parents[1]/'models/MiniMax-H3/Ref2VA')
prompt='参考图中雨后庭院的陶碗与绿叶，保持陶碗的质地与颜色，镜头从低处缓慢推近。枝叶轻轻摇动，几滴雨水落进碗里，水面反射出天空，传来水滴声和远处鸟鸣。自然光，写实风格，无人声，无音乐。'
n[5]['title']='参考图 1 · 可换图'
n[5]['size']=[310,400]
n[3]['pos'][0]=1030
n[4]['pos'][0]=1540
n[3]['title']=name
n[3]['widgets_values'][1:3]=[model,prompt]
ports=['image_1','image_2','audio_1','audio_2','video_1','video_2']+['image_'+str(i) for i in range(3,10)]+['audio_3','video_3']
ref=dict(id=6,type='VLLMOmniVideoReferences',title='参考素材 · 可追加图片、视频或音频',order=3,flags={},mode=0,pos=[710,0],size=[274,390],
         inputs=[dict(name=k,type=k.split('_')[0].upper(),link=3 if k=='image_1' else None,shape=7) for k in ports],
         outputs=[dict(name='references',type='VIDEO_REFERENCES',links=[5],slot_index=0)],
         properties={'Node name for S&R':'VLLMOmniVideoReferences'},widgets_values=[])
n[3]['order']=4
n[4]['order']=5
graph['nodes'].insert(3,ref)
graph['last_node_id']=6
graph['last_link_id']=5
graph['extra']['ds']={'scale':0.58,'offset':[130,225]}
graph['links'][2]=[3,5,0,6,0,'IMAGE']
graph['links'].append([5,6,0,3,3,'VIDEO_REFERENCES'])
n[3]['inputs'][1]['link']=None
n[3]['inputs'][3]['link']=5
p['6']={'class_type':ref['type'],'inputs':{'image_1':p['3']['inputs'].pop('first_frame')}}
p['3']['inputs'].update(prompt=prompt,model=model,references=['6',0])
for key,node in p.items():
    if key=='6':continue
    if key=='3': assert node['inputs']['model']==n[3]['widgets_values'][1]
(here/'04-api.json').write_text(json.dumps(d,ensure_ascii=False,indent=2))
(here/'user/default/workflows'/(name+'.json')).write_text(json.dumps(graph,ensure_ascii=False,indent=2))
