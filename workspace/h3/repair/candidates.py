"""Prepare three independent first-frame candidates on the assigned storyboard GPU."""
import argparse,fcntl,hashlib,json,os,re,sys,time,uuid
from pathlib import Path
from PIL import Image,ImageStat

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'workspace/storyboard'))
sys.path.insert(0,str(HERE.parent/'vision'))
from minute_worker import ready,idle,MODEL,REV
from worker import locate,MEDIA,read,sha

def request(film,number,extra,seed):
    movie,meta,ref=locate(film)
    if not 1<=number<=len(meta['shots']) or len(extra)>700 or not 0<=seed<=4294967293:
        raise ValueError('请核对镜号、构图说明和种子')
    board=meta['board']
    source=ref.parent/f'frame-{number:02}.png'
    scene=board['scenes'][(number-1)//3]
    if source.resolve()!=source or sha(source)!=scene['images'][(number-1)%3]:
        raise ValueError('原分镜校验失败')
    item=meta['shots'][number-1]
    goal=item.get('goal',item['spec']['prompt'])
    view=goal.splitlines()[-1]
    camera=extra.strip()
    if not camera:
        if '俯拍' in view:
            camera='Very high oblique aerial wide shot. Camera far above, pitched down 60 degrees. Show the same character head to toe, small in the environment, from above. Ground or water fills the frame. No horizon or sky.'
        elif '仰拍' in view:
            camera='Low angle from near ground level, looking up at the character.'
        elif '特写' in view or '近景' in view:
            camera='Tight close-up portrait of the same character, face in focus.'
        elif '远景' in view or '全景' in view:
            camera='Wide establishing shot from far away. Show the same character full length, small within the environment.'
        else:
            camera=view
    context=scene['line'].split('|')[-1 if '|' not in scene['line'] else (number-1)%3].strip()
    base=f'{camera} Same location and light. Keep the original props and exactly one adult character with unchanged hairstyle, hat and clothing. {context} Natural live-action film still. No text or inset.'
    prompts=[lead+base for lead in ['Recompose this scene from a distinctly new viewpoint. ',
        'Move the camera to the following position. Change framing dramatically. ',
        'A new camera setup in the same movie. Follow the requested camera position precisely. ']]
    return source,ref,dict(film=movie.parent.name,shot=number,manifest=sha(movie.parent/'shots.json'),
        original=sha(source),reference=sha(ref),goal=goal,composition=camera,seed=seed,prompts=prompts,model=REV)

def create(source,ref,req,folder):
    ready()
    lock=(ROOT/'locks/storyboard-8.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ['CUDA_VISIBLE_DEVICES']=idle('8')
    import torch
    from diffusers import Flux2KleinPipeline
    t=time.monotonic()
    pipe=Flux2KleinPipeline.from_pretrained(str(MODEL),torch_dtype=torch.bfloat16,local_files_only=True,use_safetensors=True).to('cuda')
    a,b=[Image.open(x).convert('RGB') for x in (source,ref)]
    rows=[]
    for i,prompt in enumerate(req['prompts']):
        with torch.inference_mode():
            im=pipe(prompt=prompt,image=[a,b] if i==1 else a,width=1344,height=768,
                guidance_scale=1.,num_inference_steps=4,generator=torch.Generator('cuda').manual_seed(req['seed']+i)).images[0].convert('RGB')
        if im.size!=(1344,768) or ImageStat.Stat(im.convert('L')).stddev[0]<8:
            raise ValueError('候选首帧尺寸或对比度异常')
        file=folder/f'option-{i+1}.png'
        im.save(file)
        rows.append(dict(index=i+1,sha256=sha(file),seed=req['seed']+i,with_reference=i==1))
        print(file.name,flush=True)
    return dict(request=req,options=rows,elapsed_s=round(time.monotonic()-t,2),peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,2))

def main():
    import tempfile
    parser=argparse.ArgumentParser()
    parser.add_argument('film')
    parser.add_argument('number',type=int)
    parser.add_argument('--extra',default='')
    parser.add_argument('--seed',type=int,default=62191)
    args=parser.parse_args()
    source,ref,req=request(args.film,args.number,args.extra,args.seed)
    base=MEDIA/'reframes'
    if base.resolve()!=base or ROOT.stat().st_dev==Path('/').stat().st_dev or MEDIA.stat().st_dev!=ROOT.stat().st_dev:
        raise ValueError('请检查数据盘')
    base.mkdir(mode=0o700,exist_ok=True)
    if base.stat().st_dev!=ROOT.stat().st_dev:
        raise ValueError('请检查目录')
    folder=base/('set-'+hashlib.sha256(json.dumps(req,sort_keys=True).encode()).hexdigest()[:20])
    if folder.exists():
        if folder.resolve()!=folder or read(folder/'set.json')['request']!=req:
            raise ValueError('候选缓存不匹配')
    else:
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            meta=create(source,ref,req,Path(tmp))
            (Path(tmp)/'set.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
            Path(tmp).rename(folder)
    print(folder.name)

if __name__=='__main__':
    os.umask(0o077)
    main()
