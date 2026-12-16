import sys,os,fcntl
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from worker import ROOT,idle,locate,sample,Image,ImageOps,SIZE,load_model,parse
movie,data,ref=locate('20261215T170004Z-ebbe9386')
imgs=sample(movie,6)
pic=ImageOps.pad(Image.open(ref).convert('RGB'),SIZE)
lock=(ROOT/'locks/storyboard-8.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
os.environ['CUDA_VISIBLE_DEVICES']=idle('8')
infer=load_model()
for label,frames,goal in [('人物缺失',imgs[:2]+[ImageOps.pad(Image.open(ROOT/'workspace/comfy/input/h3-first.png').convert('RGB'),SIZE)]*3,'近景，她一直面对镜头微笑。'),('动作反例',imgs[:5],'近景特写，她举起一把黄色雨伞遮在头顶，然后连续挥手。'),('正例',imgs[20:25],data['shots'][4]['spec']['prompt']),('同一服装换景别',imgs[:2]+[ImageOps.pad(Image.open(ROOT/'workspace/comfy/input/h3-cast-84643e5c665f25c2.png').convert('RGB'),SIZE)]*3,'中景，女守塔人一直站立在海边木桥上。')]:
    raw=infer([pic]+frames,goal)
    print(label,raw,parse(raw) is not None,flush=True)
