"""Versioned local cast boards and 15–60s films. Only the board worker sees GPU 8."""
import hashlib,io,json,os,re,subprocess,tempfile,uuid,logging
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from comfy_api.latest import InputImpl
from .film import ROOT,output,mm,inspect,media,save,digest
from .cast import CameraStory

def directory(path):
    if path.resolve()!=path or ROOT.stat().st_dev==Path('/').stat().st_dev:
        raise ValueError('请使用项目数据盘')
    path.mkdir(mode=0o700,parents=True,exist_ok=True)
    if path.stat().st_dev!=ROOT.stat().st_dev:raise ValueError('目录未挂载在项目数据盘')
    return path

def encode(meta):
    return digest(json.dumps(meta,sort_keys=True,ensure_ascii=False).encode())

def rows(text):
    return [x.strip() for x in text.splitlines() if x.strip()]

def plan(description,scenes,seed):
    lines=rows(scenes)
    if not description.strip() or not 1<=len(lines)<=4:
        raise ValueError('请填写角色设定和 1 到 4 行场景')
    result=[]
    for i,line in enumerate(lines):
        parts=[x.strip() for x in line.replace('｜','|').split('|')]
        if len(parts) not in (1,3) or not all(parts):
            raise ValueError(f'第 {i+1} 场请写一个场景，或用 | 分隔三个景别')
        setting=parts[0]
        zoom,wide=parts[1:] if len(parts)==3 else (
            'Move closer for a natural close up of the same face, with this location still visible in soft focus.',
            'A wider establishing shot. Pull back smoothly to show the surrounding location, subject on the left third.')
        prompts=[f'New film scene. Keep exactly the same adult character, face, hairstyle and clothes as the reference. {description} {setting} Medium shot. Natural cinematic photograph, no text.',
                 *[f'Keep the same character and location as this image. {description} {shot} Cinematic photograph, no lettering.' for shot in (zoom,wide)]]
        if any(len(x)>=5000 for x in prompts):raise ValueError('分镜提示词过长')
        result.append(dict(line=line,prompts=prompts,seeds=[(seed+3*i+j)%2**32 for j in range(3)]))
    return result

def prepare_board_gpu():
    # The ComfyUI-managed backend and the isolated board worker share GPU 8.
    # Never signal another service, and never interrupt a generation.
    import h3_local
    with h3_local.guard:
        if h3_local.active:
            raise RuntimeError('H3 正在推理，请等待任务结束后再生成分镜')
        if h3_local.child is not None and h3_local.child.poll() is None:
            h3_local._stop()

def run_worker(folder,request,*,planning=False):
    save(folder/'request.json',request)
    cache=directory(ROOT/'cache/storyboard')
    tmp=directory(ROOT/'tmp/storyboard')
    env=dict(PATH=str(ROOT/'envs/storyboard/bin')+':/usr/bin:/bin',HOME=str(cache),LANG='C.UTF-8',
             HF_HOME=str(cache/'hf'),HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TRANSFORMERS_OFFLINE='1',
             XDG_CACHE_HOME=str(cache),TORCH_HOME=str(cache/'torch'),CUDA_CACHE_PATH=str(cache/'cuda'),
             TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),TRITON_CACHE_DIR=str(cache/'triton'),
             OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',TMPDIR=str(tmp),TEMP=str(tmp),TMP=str(tmp))
    worker='director_worker.py' if planning else 'minute_worker.py'
    cmd=[ROOT/'envs/storyboard/bin/python','-I','-B','-u',ROOT/'workspace/storyboard'/worker,folder]
    log=folder/'worker.log'
    with log.open('w') as f:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                mm.throw_exception_if_processing_interrupted()
                try:proc.wait(timeout=1)
                except subprocess.TimeoutExpired:pass
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
    if proc.returncode:
        label='剧本规划失败。' if planning else '角色分镜未生成。请确认 GPU 8 空闲。'
        raise RuntimeError(label+str(log)+' \n'+log.read_text()[-500:])
    return json.loads((folder/'result.json').read_text())

def role_image(image):
    if image.shape[0]!=1 or image.shape[-1]!=3:
        raise ValueError('每个参考输入请选择一张 RGB 图片')
    data=io.BytesIO()
    Image.fromarray(np.rint(image[0].cpu().numpy()*255).clip(0,255).astype('uint8')).save(data,format='PNG')
    return data.getvalue()

def store_role(library,name,raw):
    ref=digest(raw)
    filename=f'role-{name}-{ref[:16]}.png'
    base=library/filename
    if not base.exists():
        with base.open('xb') as f:f.write(raw)
    if base.is_symlink() or digest(base.read_bytes())!=ref:raise ValueError('角色参考图已变化')
    return filename

class CharacterBoard:
    CATEGORY='H3 / 分镜'
    RETURN_TYPES=('H3_BOARD',)
    RETURN_NAMES=('角色分镜',)
    OUTPUT_NODE=True
    FUNCTION='create'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'reference':('IMAGE',),
            'name':('STRING',{'default':'守塔人','tooltip':'同一角色名可保留多个参考图版本。'}),
            'description':('STRING',{'multiline':True,'tooltip':'写清不变的外观、服装和画面风格。'}),
            'scenes':('STRING',{'multiline':True,'tooltip':'每行一场，自动生成中景、近景和远景。也可按 场景 | 近景 | 远景 指定三个构图。'}),
            'seed':('INT',{'default':121528,'min':0,'max':4294967295}),
            'reuse':('BOOLEAN',{'default':True,'tooltip':'校验并复用未变更的场次。需要新图时先确认 GPU 8 已分配且空闲。'})},
            'optional':{'profile':('IMAGE',{'tooltip':'同一角色的另一角度，建议使用侧面。断开后只用主图。'})},
            'hidden':{'prompt':'PROMPT','extra_pnginfo':'EXTRA_PNGINFO'}}
    def create(self,reference,name,description,scenes,seed,reuse,prompt=None,extra_pnginfo=None,profile=None):
        name=name.strip()
        if not re.fullmatch(r'[\w-]{1,40}',name):raise ValueError('角色名请用 1 到 40 个汉字、字母、数字、下划线或短横线')
        raw=role_image(reference)
        side=role_image(profile) if profile is not None else None
        if side==raw:raise ValueError('两张参考图相同，请换成另一角度或断开 profile')
        groups=plan(description,scenes,seed)
        ref=digest(raw)
        library=directory(ROOT/'workspace/comfy/input')
        filename=store_role(library,name,raw)
        if side:
            profile_name=store_role(library,name,side)
            side_ref=digest(side)
        cache=directory(ROOT/'cache/storyboard/roles'/name/ref)
        folder=directory(output()/'storyboards'/('minute-'+uuid.uuid4().hex[:12]))
        (folder/'reference.png').write_bytes(raw)
        save(folder/'api.json',dict(prompt=prompt,extra_data={'extra_pnginfo':extra_pnginfo or {}}))
        if (extra_pnginfo or {}).get('workflow'):save(folder/'workflow.json',extra_pnginfo['workflow'])
        if side:(folder/'profile.png').write_bytes(side)
        worker=ROOT/'workspace/storyboard/minute_worker.py'
        version=digest(worker.read_bytes())
        # This worker revision retains the original single-image sampling path.
        cache_version=version
        if not side and version=='e6456f82a877ca10fadeea57dd9b1a57a4f0107ea3000593b3a57bce105e41d0':
            cache_version='683d8c79260cecbea93332d326f8ad3a1f10afb1ca9148e08f35f7fb53d8e3e2'
        missing=[]
        for i,group in enumerate(groups):
            key=encode([ref,side_ref,version,group] if side else [ref,cache_version,group])
            record=cache/(key+'.json')
            hit=False
            if reuse and record.is_file():
                try:
                    items=json.loads(record.read_text())
                    files=[cache/(x+'.png') for x in items if re.fullmatch('[a-f0-9]{64}',x)]
                    if len(files)==3 and all(not f.is_symlink() and digest(f.read_bytes())==f.stem for f in files):
                        group['images']=items
                        hit=True
                except (OSError,ValueError,TypeError):pass
            group.update(key=key,reused=hit)
            if not hit:missing.append(i)
        if missing:
            if os.getenv('H3_GPU_GROUP') not in ('numa1','pair89'):
                raise ValueError('新分镜仅支持含 GPU 8 的分组')
            prepare_board_gpu()
            work=directory(folder/'generated')
            (work/'reference.png').write_bytes(raw)
            q=dict(gpu='8',ref=ref,size='1344x768',prompts=[s for i in missing for s in groups[i]['prompts']],
                   seeds=[s for i in missing for s in groups[i]['seeds']])
            if side:
                (work/'profile.png').write_bytes(side)
                q['profile']=side_ref
            meta=run_worker(work,q)
            for n,i in enumerate(missing):
                items=[]
                for item in meta['frames'][3*n:3*n+3]:
                    blob=(work/item['filename']).read_bytes()
                    h=digest(blob)
                    if h!=item['sha256']:raise ValueError('分镜校验失败')
                    dest=cache/(h+'.png')
                    if not dest.exists() or dest.is_symlink() or digest(dest.read_bytes())!=h:
                        temp=cache/(uuid.uuid4().hex+'.part')
                        temp.write_bytes(blob)
                        temp.replace(dest)
                    items.append(h)
                if len(items)!=3:raise ValueError('分镜不完整')
                groups[i]['images']=items
                save(cache/(groups[i]['key']+'.json'),items)
        gallery=[]
        frames=[]
        for group in groups:
            for h in group['images']:
                file=folder/f'frame-{len(frames)+1:02}.png'
                file.write_bytes((cache/(h+'.png')).read_bytes())
                with Image.open(file) as img:
                    if img.size!=(1344,768):raise ValueError('分镜尺寸异常')
                    frames.append(torch.from_numpy(np.array(img.convert('RGB'),dtype=np.float32)/255.).unsqueeze(0))
                gallery.append(dict(filename=file.name,subfolder=str(folder.relative_to(output())),type='output'))
        meta=dict(name=name,reference=filename,sha256=ref,description=description,scenes=groups,
                  folder=str(folder.relative_to(output())),worker=version)
        if side:meta.update(profile=profile_name,profile_sha256=side_ref)
        save(folder/'board.json',meta)
        return {'ui':{'images':gallery},'result':(dict(meta=meta,frames=frames),)}

def join(parts,dest):
    args=[]
    filters=[]
    for i,p in enumerate(parts):
        args.extend(['-threads','2','-i',p])
        filters.extend([f'[{i}:v]trim=end_frame=360,setpts=N/(24*TB),setsar=1[v{i}]',
                        f'[{i}:a]aresample=48000,apad,atrim=end_sample=720000,asetpts=N/SR/TB[a{i}]'])
    filters.append(''.join(f'[v{i}][a{i}]' for i in range(len(parts)))+f'concat=n={len(parts)}:v=1:a=1[v][a]')
    media('ffmpeg','-nostdin','-n','-xerror',*args,'-filter_complex_threads','2','-filter_complex',';'.join(filters),
          '-map','[v]','-map','[a]','-r','24','-c:v','libx264','-preset','veryfast','-threads','5',
          '-crf','15','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart',dest)
    count=len(parts)*360
    if inspect(dest,count)!=count:raise ValueError('成片帧数异常')

class StoryFilm:
    CATEGORY='H3 / 分镜'
    RETURN_TYPES=('VIDEO',)
    FUNCTION='render'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'board':('H3_BOARD',),
            'length':(['全部场次','仅第一场','前两场'],),
            'subject':('STRING',{'multiline':True,'tooltip':'共用的角色、动作和声场要求。'}),
            'script':('STRING',{'multiline':True,'tooltip':'每行一场，写三段动作与声音，用 | 分隔，每段 5 秒。'}),
            'seed':('INT',{'default':215260,'min':0,'max':4294967284}),
            'reuse':('BOOLEAN',{'default':True,'tooltip':'只生成输入变化的镜头，保留原生声音。'})},
            'optional':{'mode':(['首尾衔接','独立首帧'],{'default':'首尾衔接','tooltip':'同一机位用首尾衔接。不同角度或动作细节用独立首帧直切。'})}}
    async def render(self,board,length,subject,script,seed,reuse,mode='首尾衔接'):
        count=len(board['meta']['scenes'])
        num={'仅第一场':1,'前两场':2,'全部场次':count}[length]
        prompts=[[s.strip() for s in x.replace('｜','|').split('|')] for x in rows(script)]
        if num>count or len(prompts) not in (num,count) or any(len(r)!=3 or not all(r) for r in prompts) or not subject.strip():
            raise ValueError('请检查场数。每一场写一行，三个镜头用 | 分隔')
        info=dict(fps=24,frames=num*360,duration=num*15,board=board['meta'],shots=[],scene_count=num,
                  mode=mode,video_overlap_frames=4 if mode=='首尾衔接' else 0,audio_overlap_samples=6000,sample_rate=48000,scene_transition='cut')
        with tempfile.TemporaryDirectory(dir=directory(ROOT/'tmp/storyboard')) as tmp:
            parts=[]
            for i in range(num):
                logging.info('H3 episode scene %d/%d',i+1,num)
                mm.throw_exception_if_processing_interrupted()
                video,=await CameraStory().render(*board['frames'][3*i:3*i+3],mode=mode,
                    subject=subject,script='\n'.join(prompts[i]),seed=seed+3*i,reuse=reuse)
                for shot in video.h3_shots['shots']:
                    info['shots'].append(dict(shot,index=len(info['shots'])+1,scene=i+1,start_frame=360*i+shot['start_frame']))
                part=Path(tmp)/f'{i}.mp4'
                part.write_bytes(video.h3_native_mp4)
                parts.append(part)
                del video
            mm.throw_exception_if_processing_interrupted()
            dest=Path(tmp)/'film.mp4'
            if num>1:join(parts,dest)
            payload=(dest if num>1 else parts[0]).read_bytes()
        video=InputImpl.VideoFromFile(io.BytesIO(payload))
        video.h3_native_mp4=payload
        video.h3_shots=info
        return (video,)
