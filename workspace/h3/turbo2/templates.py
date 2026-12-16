from ready import root,json
work=root/'workspace/comfy'
stage=root/'tmp/turbo2/workflows'
def dump(p,d):
    data=json.dumps(d,ensure_ascii=False,indent=2)
    if p.exists():assert p.read_text()==data,p
    else:p.write_text(data)
for i,title in [('15','参考图有声视频'),('16','双图参考有声视频'),('17','参考视频与音频'),('18','4步首帧有声视频'),('19','4步首尾帧有声视频')]:
    ref=int(i)<18
    source=str(int(i)-(11 if ref else 6)).zfill(2)
    d=json.loads((work/(source+'-api.json')).read_text())
    p=d['prompt'];g=d['extra_data']['extra_pnginfo']['workflow']
    nodes={n['id']:n for n in g['nodes']}
    n=nodes[3]
    name=f'{i} Turbo {title}'
    n['title']=name
    n['type']=p['3']['class_type']='H3ReferenceTurbo' if ref else 'H3FrameFour'
    n['properties']={'Node name for S&R':n['type']}
    if ref:
        mode=p['2']['inputs']['audio_mode']
        seed=p['1']['inputs']['seed']
        prompt=p['3']['inputs']['prompt']
        del p['1'],p['2']
        p['3']['inputs']=dict(references=['6',0],preset='8 步',audio_mode=mode,prompt=prompt,seed=seed)
        n.update(inputs=[dict(name='references',type='VIDEO_REFERENCES',link=5)],
                 widgets_values=['8 步',mode,prompt,seed,'fixed'],pos=[713,0],size=[476,425])
        nodes[4].update(pos=[1240,0],size=[485,358])
        nodes[5]['pos']=[0,0]
        if 7 in nodes:nodes[7]['pos']=[0,395]
        nodes[6]['pos']=[360,0]
        g['nodes']=[nodes[j] for j in (5,7,6,3,4) if j in nodes]
        g['links']=[link for link in g['links'] if link[0] not in [1,2]]
        for link in g['links']:
            if link[0]==5:link[4]=0
        for j,node in enumerate(g['nodes']):node['order']=j
        g['extra']['ds']=dict(scale=.72,offset=[129,133])
    dump(work/(i+'-api.json'),d)
    dump(stage/(name+'.json'),g)
    if ref:
        p['3']['inputs']['preset']='4 步'
        n['widgets_values'][0]='4 步'
        dump(work/(i+'q-api.json'),d)
