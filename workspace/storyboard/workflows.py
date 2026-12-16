"""07 makes a three-panel board. 08 passes two frames into H3 on a single run."""
from pathlib import Path
import json
root=Path(__file__).resolve().parents[2]
work=root/'workspace/comfy'
first=('A single vivid yellow origami paper boat floating on a still blue-green garden pond, positioned in the left third of the frame, with open water on its right. '
       'The whole boat is visible with crisp folds and a triangular center peak, about one quarter the width of the image. A few soft out-of-focus green reed leaves near the top left, warm flecks of early sunlight reflected on the water. '
       'Low camera at water level, live action cinematic close-up, quiet and poetic, soft morning haze, natural film grain. No writing, no people.')
second='Show this same yellow paper boat from directly overhead. Its bright folds and a few radiating ripples stand out against the deep teal water of the same pond. Keep the full boat in frame.'
last='Keep exactly the same wide camera framing, pond, sunlight and background as the original photo. Move the single yellow origami paper boat from the left third to the right third of the pond, leaving empty water on the left, and add a subtle trailing wake. Keep its size and folds unchanged.'
motion='清晨的池塘，固定机位，低角度近景。一只黄色折纸船从画面左侧平稳漂向右侧，船尾留下一道细微的波纹。阳光在水面轻轻闪烁，水边树叶微微晃动。只有一只纸船，始终完整入画。轻柔的水声、微风和远处的鸟鸣，无人声，无配乐。'
for idx,name in [('07','07 Klein 文生图与分镜'),('08','08 Klein 首尾帧到 H3 有声视频')]:
    linked=idx=='08'
    job=json.loads((work/'03-api.json').read_text())
    p=job['prompt']
    graph=job['extra_data']['extra_pnginfo']['workflow']
    nodes={n['id']:n for n in graph['nodes']}
    fields=['scene','next_scene','final_scene','seed','size','gpu']
    values=[first,'' if linked else second,last,121307,'1344x768','7']
    links=[3,None,4] if linked else [None]*3
    node=dict(id=7,type='KleinStory',title='Klein · 首尾帧' if linked else 'Klein · 分镜草图',pos=[365,0] if linked else [0,0],size=[470,815] if linked else [640,865],flags={},order=0,mode=0,
        inputs=[dict(name=k,type=v,link=None,widget={'name':k}) for k,v in zip(fields,['STRING','STRING','STRING','INT','COMBO','COMBO'])],
        outputs=[dict(name=k,type='IMAGE',links=[links[i]] if links[i] else [],slot_index=i) for i,k in enumerate(['首帧','第二张','尾帧'])],
        properties={'Node name for S&R':'KleinStory'},widgets_values=values[:4]+['fixed']+values[4:])
    if linked:
        for i in (5,6):del p[str(i)]
        nodes[3].update(pos=[915,0],title='H3 · 首尾帧生成有声视频')
        nodes[4]['pos']=[1410,0]
        nodes[3]['widgets_values'][2]=motion
        nodes[1]['widgets_values'][6]=121308
        p['1']['inputs']['seed']=121308
        p['3']['inputs'].update(prompt=motion,first_frame=['7',0],last_frame=['7',2])
        graph['links'][2:4]=[[3,7,0,3,1,'IMAGE'],[4,7,2,3,2,'IMAGE']]
        graph['nodes']=[node]+[nodes[i] for i in (1,2,3,4)]
        graph['extra']['ds']={'scale':0.60,'offset':[120,155]}
    else:
        p.clear()
        graph.update(nodes=[node],links=[],last_link_id=0)
        graph['extra']['ds']={'scale':0.78,'offset':[525,128]}
    p['7']=dict(class_type='KleinStory',inputs=dict(zip(fields,values)))
    graph['last_node_id']=7
    for order,n in enumerate(graph['nodes']):n['order']=order
    (work/(idx+'-api.json')).write_text(json.dumps(job,ensure_ascii=False,indent=2))
    (work/'user/default/workflows'/(name+'.json')).write_text(json.dumps(graph,ensure_ascii=False,indent=2))
