"""One local FLUX.2 Klein job. No downloads or resident service."""
import sys,os,json,time,hashlib,subprocess,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
LOG=ROOT/'logs/storyboard'
MODEL=ROOT/'models/FLUX.2-klein-4B'
REV='e7b7dc27f91deacad38e78976d1f2b499d76a294'
def load(path):
    return json.loads(path.read_text())
def ready():
    state=load(LOG/'status.json')
    if state['state']!='complete' or not state.get('all_hashes_verified') or state['revision']!=REV:
        raise RuntimeError('图片权重尚未校验完成，请查看 bin/storyboard-status')
    manifest=load(LOG/'manifest.json')
    verified=load(LOG/'verified.json')
    if manifest['revision']!=REV or len(verified)!=len(manifest['files']) or len(verified)!=20:
        raise RuntimeError('图片模型清单不完整')
    for v,x in zip(verified,manifest['files']):
        p=MODEL/x['rfilename']
        s=p.stat()
        if not (p.resolve().is_relative_to(MODEL) and v['file']==x['rfilename'] and v['hash_verified'] and s.st_size==v['bytes']==x['size'] and s.st_mtime_ns==v['mtime_ns'] and s.st_dev==ROOT.stat().st_dev):
            raise RuntimeError('模型文件已变化 '+str(p))
def smi(*args):
    return subprocess.check_output(['nvidia-smi',*args,'--format=csv,noheader,nounits'],text=True,timeout=20).strip()
def idle(gpu):
    if gpu not in ('8',):raise ValueError('角色分镜只使用 GPU 8')
    uid,mem,util,free=[s.strip() for s in smi('-i',gpu,'--query-gpu=uuid,memory.used,utilization.gpu,memory.free').split(',')]
    if int(mem)>100 or int(util)>=5 or int(free)<24576 or smi('-i',gpu,'--query-compute-apps=pid'):
        raise RuntimeError('GPU '+gpu+' 正在使用或显存不足，本次未启动图片推理')
    return uid
def run(folder):
    if ROOT.stat().st_dev==Path('/').stat().st_dev or folder.stat().st_dev!=ROOT.stat().st_dev or not folder.is_relative_to(ROOT/'outputs/h3/comfyui/storyboards'):
        raise RuntimeError('分镜只能保存在项目数据盘')
    ready()
    q=load(folder/'request.json')
    gpu=str(q['gpu'])
    if gpu not in ('8',):raise ValueError(gpu)
    lock=(ROOT/'locks'/('storyboard-'+gpu+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    uid=idle(gpu)
    os.environ['CUDA_VISIBLE_DEVICES']=uid
    start=time.monotonic()
    import torch
    from diffusers import Flux2KleinPipeline
    from PIL import Image,ImageStat
    width,height=map(int,q['size'].split('x'))
    if (width,height) not in [(1344,768),(768,1344),(1024,1024)]:raise ValueError('unsupported canvas')
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():raise RuntimeError('需要一张支持 BF16 的显卡')
    prompts=q['prompts']
    if not len(prompts) in (3,6,9,12) or not all(isinstance(p,str) and p.strip() and len(p)<5000 for p in prompts):raise ValueError('分镜提示词不能为空或超过 4999 字')
    pipe=Flux2KleinPipeline.from_pretrained(str(MODEL),torch_dtype=torch.bfloat16,local_files_only=True,use_safetensors=True).to('cuda')
    ref=Image.open(folder/'reference.png').convert('RGB')
    assert hashlib.sha256((folder/'reference.png').read_bytes()).hexdigest()==q['ref']
    profile=None
    if 'profile' in q:
        second=folder/'profile.png'
        if hashlib.sha256(second.read_bytes()).hexdigest()!=q['profile']:
            raise ValueError('侧面参考图校验失败')
        profile=Image.open(second).convert('RGB')
    frames=[]
    metadata=dict(model=MODEL.name,revision=REV,precision='bf16',steps=4,guidance_scale=1.,gpu=gpu,load_s=round(time.monotonic()-start,3),frames=[])
    for i,prompt in enumerate(prompts):
        seed=q['seeds'][i]
        t=time.monotonic()
        args=dict(prompt=prompt,width=width,height=height,guidance_scale=1.,num_inference_steps=4,generator=torch.Generator('cuda').manual_seed(seed))
        args['image']=ref if i%3==0 else frames[i-i%3]
        if profile is not None:
            args['image']=[ref,profile] if i%3==0 else [frames[i-i%3],ref,profile]
        with torch.inference_mode():
            image=pipe(**args).images[0].convert('RGB')
        if image.size!=(width,height) or ImageStat.Stat(image.convert('L')).stddev[0]<1:
            raise ValueError('分镜尺寸错误或为空画面')
        fn=folder/f'frame-{i+1:02}.png'
        image.save(fn)
        frames.append(image)
        metadata['frames'].append(dict(filename=fn.name,seed=seed,seconds=round(time.monotonic()-t,3),reference='reference.png' if not i%3 else f'frame-{i-i%3+1:02}.png',sha256=hashlib.sha256(fn.read_bytes()).hexdigest()))
        if profile is not None:
            metadata['frames'][-1]['references']=([f'frame-{i-i%3+1:02}.png'] if i%3 else [])+['reference.png','profile.png']
        print('Saved',fn.name,flush=True)
    metadata.update(elapsed_s=round(time.monotonic()-start,3),peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,1))
    (folder/'result.json').write_text(json.dumps(metadata,indent=2))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='check':ready()
    elif sys.argv[1]=='idle':print(idle(sys.argv[2]))
    else: run(Path(sys.argv[1]).resolve())
