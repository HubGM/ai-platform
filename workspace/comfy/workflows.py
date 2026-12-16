"""Build personal ComfyUI graph + matching API prompt for each local H3 mode."""
import json
from pathlib import Path
import copy

here=Path(__file__).resolve().parent
up=here/'ComfyUI-0.48.0/custom_nodes/ComfyUI-vLLM-Omni/example_workflows'
def nodes(name):
    return {n['id']:n for n in json.loads((up/name).read_text())['nodes']}
t=nodes('MiniMax_H3_Text_to_Video.json')
i=nodes('vLLM-Omni MiniMax H3 Image to Video.json')
url="http://127.0.0.1:8091/v1"
model=str(here.parents[1]/'models/MiniMax-H3/FL2VA')
for count,task in enumerate(['01 H3 文生视频','02 H3 首帧生视频','03 H3 首尾帧生视频']):
    api={}
    links=[]
    graph=[]
    def node(src,idx,title,x,y,w,h,values,fields):
        n=copy.deepcopy(src)
        n.update(id=idx,title=title,pos=[x,y],size=[w,h],order=len(graph),widgets_values=values)
        for port in n['inputs']: port['link']=None
        for port in n['outputs']: port['links']=[]
        graph.append(n)
        api[str(idx)]={'class_type':n['type'],'inputs':dict(zip(fields,values))}
        return n
    def link(a,b,key):
        target=next(k for k,p in enumerate(b['inputs']) if p['name']==key)
        num=len(links)+1
        links.append([num,a['id'],0,b['id'],target,a['outputs'][0]['type']])
        b['inputs'][target]['link']=num
        a['outputs'][0]['links'].append(num)
        api[str(b['id'])]['inputs'][key]=[str(a['id']),0]
    sampling=node(t[1],1,'采样步数与种子',0,0,308,265,[1,50,1.,1.,False,False,1209,'fixed'],
        ['n','num_inference_steps','guidance_scale','true_cfg_scale','vae_use_slicing','vae_use_tiling','seed'])
    params=node(t[2],2,'原生声音与画面参数',0,340,308,263,[3.,12.,'native',False,'full',311,39,0.],
        ['audio_flow_shift','flow_shift','audio_mode','long_video','long_video_mode','continuation_window_frames','continuation_overlap_frames','latent_upscale'])
    pics=[]
    for j in range(count):
        pics.append(node(i[j+1],5+j,['首帧 · 可换图','尾帧 · 可换图'][j],357,j*353,285,292,
          [['h3-first.png','h3-last.png'][j],'image'],['image']))
    dx=340 if count else 0
    prompt=('微距特写，木质窗檐下垂着一枚透明的玻璃风铃，蓝色纸签被夏日微风吹动，玻璃铃舌轻碰铃壁，发出两声清亮的叮铃声，远处有轻微蝉鸣。背景是虚化的绿叶，阳光透过树叶形成金色光斑，固定镜头，写实自然光，无音乐、无人声。' if not count else '镜头固定，雨后庭院，绿叶尖的一滴水落入陶碗，水面泛起细小的圆形涟漪。伴随清脆的水滴声与远处的鸟鸣，无音乐。')
    gen=node(i[8],3,task,370+dx,0,440,633,[url,model,prompt,'',1344,768,24,5.0],
        ['url','model','prompt','negative_prompt','width','height','fps','duration'])
    gen['inputs'][8:8]=[dict(name=k,type=v,link=None,shape=7) for k,v in [('latent_edit','LATENT_MASK_EDITING'),('timeline_guides','H3_TIMELINE_GUIDES')]]
    save=node(dict(type='H3SaveClip',flags={},mode=0,inputs=[dict(name="video",type="VIDEO",link=None)],outputs=[],
        properties={"Node name for S&R":"H3SaveClip"}),4,'成片 · 原片与有声预览',880+dx,0,440,338,[],[])
    link(sampling,gen,'sampling_params')
    link(params,gen,'model_params')
    for pic,k in zip(pics,['first_frame','last_frame']):link(pic,gen,k)
    link(gen,save,'video')
    data=dict(last_node_id=4+count,last_link_id=len(links),nodes=graph,links=links,groups=[],config={},extra={'ds':{'scale':0.66 if count else 0.78,'offset':[112,174]}},version=0.4)
    def write(file,obj):
        file.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    write(here/'user/default/workflows'/(task+'.json'),data)
    write(here/(task[:2]+'-api.json'),{'prompt':api,'extra_data':{'extra_pnginfo':{'workflow':data}}})
