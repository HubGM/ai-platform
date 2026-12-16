from pathlib import Path
import json

def build(number, title, kind, fields, caption, save):
    app=Path('workspace/comfy')
    src='33' if save else '35'
    job=json.loads((app/f'{src}-api.json').read_text())
    graph=job['extra_data']['extra_pnginfo']['workflow']
    sink=next(n for n in graph['nodes'] if n['id']==(4 if save else 7))
    sink.update(order=1,pos=[790,35],size=[640,730],title='新版本 · 原片保持不变' if save else '推荐结果和离线报告路径')
    link=4 if save else 8
    typ='VIDEO' if save else 'STRING'
    node=dict(id=2,type=kind,title=caption,order=0,mode=0,flags={},inputs=[],
              outputs=[dict(name='video' if save else '版本对照',type=typ,links=[link])],
              properties={'Node name for S&R':kind},pos=[0,35],size=[680,510 if save else 730],
              widgets_values=list(fields.values()))
    graph.update(nodes=[node,sink],links=[[link,2,0,sink['id'],0,typ]],last_node_id=sink['id'],
                 last_link_id=link,extra=dict(ds=dict(scale=.82,offset=[96,108])))
    job['prompt']={'2':dict(class_type=kind,inputs=fields),str(sink['id']):dict(class_type=sink['type'],inputs={'video' if save else 'source':['2',0]})}
    for path,data in [(app/f'{number}-api.json',job),(Path('tmp/longform/workflows')/f'{number} H3 {title}.json',graph)]:
        path.write_text(json.dumps(data,ensure_ascii=False,indent=2))

build(38,'按问题重拍','H3SmartRepair',dict(report='vision-1d14c143dfa9',shot=0,mode='自动',composition='',option=1,image_seed=62191,motion='保持高位俯拍远景，镜头平稳缓慢升高，女守塔人全身留在栈桥中央，略抬头朝右侧红帆安心微笑，右上方红帆船缓缓前行。只有海浪声与轻风声。'),
      '36 审片编号 · 构图重画首帧 / 动作保留首帧',True)
build(39,'低音量修复','H3QuietAudio',dict(film='20261215T105017Z-34c39e67',gain=12),
      '低电平区间提升 · 保留原视频流 · CPU',True)
build(40,'重拍版本对照','H3CompareTakes',dict(film='latest'),'先用 36 审核重拍版 · 比较同一镜头',False)
