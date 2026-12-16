"""Generate two more Ref2VA workflow graphs and matching API requests."""
import json,copy
from pathlib import Path
here=Path(__file__).resolve().parent
for idx,title,seed,text in [
  ('05','双图参考生视频',121305,'固定机位，一个连贯的写实特写镜头。沿用图1中雨后庭院、绿叶和石台上的浅色陶碗，把图2中带蓝色纸签的透明玻璃风铃悬挂在陶碗的右上方。画面同时看见完整的风铃和碗。风吹动蓝色纸签，铃舌轻碰玻璃发出清脆铃声，一滴雨水落入碗中，水面泛起涟漪。自然环境音，无人声、无音乐。'),
  ('06','视频与音频联合生成',121306,'保持参考视频里雨后庭院中陶碗的位置和水滴落入碗中时的运动，固定机位，连续镜头。在画面上方添一枚透明玻璃风铃，下面系着蓝色纸签。微风拂动纸签，风铃随着铃声轻轻摇摆，水面泛起涟漪。自然写实，柔和的清晨侧光。')]:
    d=json.loads((here/'04-api.json').read_text())
    p=d['prompt']
    g=d['extra_data']['extra_pnginfo']['workflow']
    n={v['id']:v for v in g['nodes']}
    name=idx+' H3 '+title
    n[3]['title']=name
    n[3]['widgets_values'][2]=p['3']['inputs']['prompt']=text
    n[1]['widgets_values'][6]=p['1']['inputs']['seed']=seed
    n[2]['widgets_values'][2]=p['2']['inputs']['audio_mode']='native' if idx=='05' else 'lock_source'
    g['last_node_id']=7
    g['last_link_id']=6
    g['extra']['ds']={'scale':0.60,'offset':[115,140]}
    g['links']=[l for l in g['links'] if l[0]!=3]
    n[6]['inputs'][0]['link']=None
    n[6]['pos']=[710,75]
    p['6']['inputs']={}
    n[7]=copy.deepcopy(n[5])
    g['nodes'].insert(3,n[7])
    for j,v in enumerate(g['nodes']):v['order']=j
    items=[('image_1','h3-first.png','图 1 · 场景与陶碗'),('image_2','h3-ref-chime.png','图 2 · 玻璃风铃')] if idx=='05' else [('video_1','h3-ref-bowl-silent.mp4','参考视频 · 无声庭院'),('audio_1','h3-ref-bell.wav','独立音轨 · 风铃声')]
    for j,(port,filename,label) in enumerate(items):
        uid=(5,7)[j]
        link=(3,6)[j]
        kind=port.split('_')[0]
        typ='Load'+kind.title()
        key={'image':'image','audio':'audio','video':'file'}[kind]
        slot=next(i for i,x in enumerate(n[6]['inputs']) if x['name']==port)
        n[6]['inputs'][slot]['link']=link
        g['links'].append([link,uid,0,6,slot,kind.upper()])
        n[uid].update(id=uid,pos=[353,370*j],size=[309,313],title=label)
        if kind=='image':
            n[uid]['widgets_values']=[filename,'image']
            n[uid]['outputs'][0]['links']=[link]
        else:
            n[uid].update(type=typ,inputs=[],outputs=[dict(name=kind.upper(),type=kind.upper(),links=[link],slot_index=0)],widgets_values=[filename],properties={'Node name for S&R':typ})
        p[str(uid)]={'class_type':typ,'inputs':{key:filename}}
        p['6']['inputs'][port]=[str(uid),0]
    (here/(idx+'-api.json')).write_text(json.dumps(d,ensure_ascii=False,indent=2))
    (here/'user/default/workflows'/(name+'.json')).write_text(json.dumps(g,ensure_ascii=False,indent=2))
