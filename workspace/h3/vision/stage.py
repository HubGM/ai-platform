from pathlib import Path
import json

def build(number, title, kind, fields, caption, save):
    app=Path('workspace/comfy')
    src='33' if save else '35'
    job=json.loads((app/f'{src}-api.json').read_text())
    graph=job['extra_data']['extra_pnginfo']['workflow']
    sink=next(n for n in graph['nodes'] if n['id']==(4 if save else 7))
    sink.update(order=1,pos=[790,35],size=[640,730],title='新版本 · 原片保持不变' if save else '逐镜结论和离线报告路径')
    link=4 if save else 8
    typ='VIDEO' if save else 'STRING'
    node=dict(id=2,type=kind,title=caption,order=0,mode=0,flags={},inputs=[],
              outputs=[dict(name='video' if save else '审片结果',type=typ,links=[link])],
              properties={'Node name for S&R':kind},pos=[0,35],size=[680,390 if save else 730],
              widgets_values=list(fields.values()))
    graph.update(nodes=[node,sink],links=[[link,2,0,sink['id'],0,typ]],last_node_id=sink['id'],
                 last_link_id=link,extra=dict(ds=dict(scale=.82,offset=[96,108])))
    job['prompt']={'2':dict(class_type=kind,inputs=fields),str(sink['id']):dict(class_type=sink['type'],inputs={'video' if save else 'source':['2',0]})}
    for path,data in [(app/f'{number}-api.json',job),(Path('tmp/longform/workflows')/f'{number} H3 {title}.json',graph)]:
        path.write_text(json.dumps(data,ensure_ascii=False,indent=2))

build(36,'角色与动作审片','H3VisionReview',dict(film='20261215T170004Z-ebbe9386'),
      '成片编号或 latest · 逐镜抽帧 · GPU 8',False)
build(37,'单镜重拍与合成','H3Retake',dict(report='latest',shot=0,motion='',seed_delta=1),
      '审片报告编号 · 0 自动选一镜 · 动作可留空',True)
