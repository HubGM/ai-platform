from pathlib import Path
import json
c=Path('workspace/comfy')
for k,title,kind,job in [('34','候选分镜筛选','分镜','minute-5de7b0e33994'),('35','成片音画质检','成片','20261215T170004Z-ebbe9386')]:
    template=json.loads((c/'32-api.json').read_text())
    g=template['extra_data']['extra_pnginfo']['workflow']
    preview=next(n for n in g['nodes'] if n['id']==7)
    preview.update(pos=[820,35],title='检查结果 · 末行是离线报告路径',size=[590,680],order=1)
    node=dict(id=2,type='H3QualityReview',title=kind+'检查 · 填目录编号，或 latest 取最新记录',order=0,mode=0,flags={},
              inputs=[],outputs=[dict(name='检查结果',type='STRING',links=[8])],properties={'Node name for S&R':'H3QualityReview'},
              pos=[0,35],size=[710,690],widgets_values=[kind,job])
    g.update(nodes=[node,preview],links=[[8,2,0,7,0,'STRING']],extra=dict(ds=dict(scale=.82,offset=[96,108])))
    template['prompt']={'2':dict(class_type='H3QualityReview',inputs=dict(kind=kind,job=job)),
                        '7':dict(class_type='PreviewAny',inputs=dict(source=['2',0]))}
    for f,data in [(c/f'{k}-api.json',template),(Path('tmp/longform/workflows')/f'{k} H3 {title}.json',g)]:
        f.write_text(json.dumps(data,ensure_ascii=False,indent=2))
