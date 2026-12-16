from pathlib import Path
import json
root=Path(__file__).resolve().parents[3]
work=root/'workspace/comfy'
for idx,source,title in [('12','02','首帧有声视频'),('13','03','首尾帧有声视频'),('14','09','三镜头有声短片')]:
    d=json.loads((work/(source+'-api.json')).read_text())
    g=d['extra_data']['extra_pnginfo']['workflow']
    nodes={n['id']:n for n in g['nodes']}
    p=d['prompt']
    n=nodes[3]
    typ='H3TurboShots' if idx=='14' else 'H3TurboFrame'
    name=idx+' Turbo 8步'+title
    n.update(type=typ,title=name,properties={'Node name for S&R':typ})
    if idx=='14':
        n.update(size=[334,125],widgets_values=[True])
        n['inputs']=[x for x in n['inputs'] if x['name']!='steps']
        inputs=dict(plan=['1',0],reuse=True)
    else:
        both=idx=='13'
        motion=p['3']['inputs']['prompt'];seed=p['1']['inputs']['seed']
        inputs=dict(first_frame=['5',0],prompt=motion,seed=seed)
        if both:inputs.update(last_frame=['6',0])
        n.update(pos=[390,0],size=[464,380],inputs=[dict(name='first_frame',type='IMAGE',link=1),dict(name='last_frame',type='IMAGE',link=2 if both else None)],widgets_values=[motion,seed,'fixed'])
        n['outputs'][0]['links']=[3 if both else 2]
        nodes[5]['pos']=[0,0];nodes[5]['outputs'][0]['links']=[1]
        nodes[4].update(pos=[943,0],size=[500,360])
        nodes[4]['inputs'][0]['link']=3 if both else 2
        arr=[nodes[5]]
        links=[[1,5,0,3,0,'IMAGE']]
        if both:
            nodes[6]['pos']=[0,365];nodes[6]['outputs'][0]['links']=[2]
            arr.append(nodes[6]);links.append([2,6,0,3,1,'IMAGE'])
        links.append([len(links)+1,3,0,4,0,'VIDEO'])
        g.update(nodes=arr+[n,nodes[4]],links=links,last_link_id=len(links))
        g['extra']['ds']=dict(scale=.84,offset=[146,142])
        del p['1'],p['2']
    p['3']=dict(class_type=typ,inputs=inputs)
    for order,node in enumerate(g['nodes']):node['order']=order
    for path,data in [(work/(idx+'-api.json'),d),(root/'tmp/turbo/workflows'/(name+'.json'),g)]:path.write_text(json.dumps(data,indent=2,ensure_ascii=False))
