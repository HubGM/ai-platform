from pathlib import Path
import json
root=Path(__file__).resolve().parents[2]
work=root/'workspace/comfy'
orig=json.loads((work/'07-api.json').read_text())['prompt']['7']['inputs']
subject,scene=orig['scene'].split(' positioned',1)
script='\n'.join([
    ('positioned'+scene+' | 水面低机位，黄色折纸船在微风中缓缓向右漂动，船边漾开一圈涟漪，阳光闪烁。轻微的水声和远处鸟鸣，无配乐，无人声。'),
    orig['next_scene']+' | 垂直俯拍，镜头固定。一滴水落在黄色纸船旁，水纹扩散，船身轻轻转动。清晰的一声水滴，伴有微风和远处鸟鸣，无配乐，无人声。',
    orig['final_scene']+' | 回到水面高度，黄色纸船继续向右漂去，镜头缓慢拉远，水面恢复平静。水声渐弱，芦苇沙沙响，远处鸟鸣，无配乐，无人声。'])
nodes=[];prompt={}
def node(i,typ,title,pos,size,data,widgets,source=None,dest=None):
    inputs=[]
    if source:
        name,kind,link,origin=source
        inputs.append(dict(name=name,type=kind,link=link))
        data={name:[str(origin),0],**data}
    outputs=[]
    if dest:
        name,kind,link=dest
        outputs.append(dict(name=name,type=kind,links=[link],slot_index=0))
    prompt[str(i)]=dict(class_type=typ,inputs=data)
    nodes.append(dict(id=i,type=typ,title=title,pos=pos,size=size,flags={},order=len(nodes),mode=0,inputs=inputs,outputs=outputs,properties={'Node name for S&R':typ},widgets_values=widgets))
node(1,'H3ShotPlan','01  剧本与分镜 · 每行一镜，画面 | 动作与声音',[0,0],[620,790],
     dict(subject=subject,script=script,seed=121307,gpu='7'),[subject,script,121307,'fixed','7'],dest=('三镜分镜','H3_PLAN',1))
node(3,'H3ThreeShots','02  H3 逐镜生成 · 每镜 5 秒',[705,0],[315,150],dict(steps=50,reuse=True),[50,True],('plan','H3_PLAN',1,1),('三段原片','H3_TAKES',2))
node(4,'H3ShortCut','03  自动剪辑 · 15 秒有声预览',[1100,0],[580,420],{},[],('takes','H3_TAKES',2,3))
graph=dict(last_node_id=4,last_link_id=2,nodes=nodes,links=[[1,1,0,3,0,'H3_PLAN'],[2,3,0,4,0,'H3_TAKES']],groups=[],config={},extra={'ds':dict(scale=.74,offset=[115,145])},version=.4)
job=dict(prompt=prompt,extra_data=dict(extra_pnginfo=dict(workflow=graph)))
for path,obj in [(work/'09-api.json',job),(work/'user/default/workflows/09 三镜头有声短片.json',graph)]:
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
