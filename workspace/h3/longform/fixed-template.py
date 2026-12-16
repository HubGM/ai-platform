from pathlib import Path
import json,copy,hashlib
root=Path(__file__).resolve().parents[3]
work=root/'workspace/comfy'
board=root/'outputs/h3/comfyui/storyboards/20261214T091914Z-0ea61914'
title='22 H3 三机位有声短片'
d=json.loads((work/'19-api.json').read_text())
p=d['prompt'];g=d['extra_data']['extra_pnginfo']['workflow']
nodes={n['id']:n for n in g['nodes']}
nodes[7]=copy.deepcopy(nodes[6]);p['7']=copy.deepcopy(p['6'])
links=[];inputs=[];fields={}
for j,port in enumerate(['view_a','view_b','view_c']):
    key=5+j
    src=board/f'frame-{j+1:02}.png'
    data=src.read_bytes()
    f='h3-steps-'+hashlib.sha256(data).hexdigest()[:16]+'.png'
    dest=work/'input'/f
    if dest.exists():assert dest.read_bytes()==data
    else:dest.write_bytes(data)
    n=nodes[key]
    n.update(id=key,pos=[0,j*361],size=[310,307],title='机位 '+'ABC'[j]+' · 首尾构图')
    n['widgets_values'][0]=p[str(key)]['inputs']['image']=f
    n['outputs'][0]['links']=[j+1]
    links.append([j+1,key,0,3,j,'IMAGE'])
    inputs.append(dict(name=port,type='IMAGE',link=j+1))
    fields[port]=[str(key),0]
name='H3FixedShots'
subject='镜头完全固定，画面始终保留同一只完整明黄色折纸船。雨后花园的青绿池塘，晨光穿过树叶，写实自然，船在原处轻轻起伏，保持折痕和形状。环境声为连续轻柔的水声和鸟鸣，没有音乐、人声和文字。'
script="""水面低视角，微风从左边拂过，纸船旁一圈圈细小的波纹缓慢散开，树叶沙沙响。
俯拍，纸船旁先后落下两颗水滴，发出轻脆的滴答声。小船在同一位置微微摇摆。
水面低视角，阳光在水中闪烁，远处传来鸟鸣。风渐小，船的倒影渐渐清晰。
风重新吹动背景中的芦苇，细密的水纹穿过船底。两声轻轻的鸟鸣由远而近。
俯拍下的纸船顺着水波极轻地转动又恢复，水面映出缓缓掠过的树影。听见连续的微风。
阳光洒在船尖，涟漪越来越小，纸船的倒影恢复宁静，鸟鸣远去，只留下池水轻响。"""
for idx,duration in [('22','30 秒'),('22b','60 秒')]:
    args=dict(duration=duration,subject=subject,script=script,seed=121430,reuse=True)
    n=nodes[3]
    n.update(type=name,title=title,properties={'Node name for S&R':name},inputs=inputs,pos=[365,75],size=[613,749],widgets_values=[duration,subject,script,121430,'fixed',True])
    n['outputs'][0]['links']=[4]
    p['3']=dict(class_type=name,inputs=dict(**fields,**args))
    nodes[4].update(pos=[1032,75],title='成片 · 有声预览与镜头记录')
    nodes[4]['inputs'][0]['link']=4
    g.update(nodes=[nodes[x] for x in [5,6,7,3,4]],last_node_id=7,last_link_id=4,links=links+[[4,3,0,4,0,'VIDEO']])
    for j,node in enumerate(g['nodes']):node['order']=j
    g['extra']['ds']=dict(scale=.70,offset=[125,128])
    (work/f'{idx}-api.json').write_text(json.dumps(d,ensure_ascii=False,indent=2))
    if idx=='22':(root/'tmp/longform/workflows'/(title+'.json')).write_text(json.dumps(g,ensure_ascii=False,indent=2))
