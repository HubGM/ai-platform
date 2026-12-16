"""Fixed-composition shots with independently cached H3 generations."""
from .film import ROOT,BASE,MODEL,media,inspect,save,digest,mm,ProgressBar
from h3_local import turbo2_lora,TURBO2
from comfy_api.latest import InputImpl
from pathlib import Path
import json,os,subprocess,uuid,time,io,logging

def assemble(paths,master,blend=False):
    filters=[];inputs=[]
    for i,f in enumerate(paths):
        inputs+=['-i',f]
        if blend:
            filters.append(f'[{i}:v]trim=end_frame=243,fps=24,settb=1/24,setpts=N,setsar=1,format=yuv444p[v{i}]')
        else:
            filters.append(f'[{i}:v]trim=end_frame=240,setpts=N/(24*TB),setsar=1[v{i}]')
        # The spare three source frames provide 125 ms of real audio for the outgoing mix.
        samples=480000+(6000 if i<len(paths)-1 else 0)
        filters.append(f'[{i}:a]aformat=channel_layouts=stereo,loudnorm=I=-19:TP=-2:LRA=9,aresample=48000,apad,atrim=end_sample={samples},asetpts=N/SR/TB[a{i}]')
    if blend:
        prior='v0'
        for i in range(1,len(paths)):
            filters.append(f'[{prior}][v{i}]xfade=transition=fade:duration=0.125:offset={10*i}[mix{i}]')
            prior=f'mix{i}'
        filters.append(f'[{prior}]trim=end_frame={240*len(paths)},format=yuv420p[v]')
    else:
        filters.append(''.join(f'[v{i}]' for i in range(len(paths)))+f'concat=n={len(paths)}:v=1:a=0[v]')
    a='a0'
    for i in range(1,len(paths)):
        filters.append(f'[{a}][a{i}]acrossfade=ns=6000:c1=qsin:c2=qsin[m{i}]')
        a=f'm{i}'
    filters.append(f'[{a}]afade=t=in:d=0.04,afade=t=out:st={10*len(paths)-.15}:d=0.15[a]')
    media('ffmpeg','-nostdin','-n','-xerror',*inputs,'-filter_complex_threads','2','-filter_complex',';'.join(filters),
          '-map','[v]','-map','[a]','-c:v','libx264','-preset','veryfast','-threads','5','-crf','15','-pix_fmt','yuv420p',
          '-r','24','-c:a','aac','-b:a','192k','-movflags','+faststart',master)
    if inspect(master,len(paths)*240)!=len(paths)*240:raise ValueError('合成时长不符')

class FixedShots:
    blend=False
    CATEGORY='H3 / 分镜'
    RETURN_TYPES=('VIDEO',)
    FUNCTION='render'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'view_a':('IMAGE',),'view_b':('IMAGE',),'view_c':('IMAGE',),
            'duration':(['30 秒','60 秒'],),
            'subject':('STRING',{'multiline':True,'tooltip':'三幅构图共同的主体、光线和声音。每幅图同时约束该镜的起点与终点。'}),
            'script':('STRING',{'multiline':True,'tooltip':'每行一镜，按 A、B、C 顺序。30 秒使用前三行，60 秒使用六行，后半段再用同一组图。'}),
            'seed':('INT',{'default':121430,'min':0,'max':4294967289}),
            'reuse':('BOOLEAN',{'default':True,'tooltip':'输入和参数相同时复用通过校验的单镜原片。计时实验请关闭。'})}}
    async def render(self,view_a,view_b,view_c,duration,subject,script,seed,reuse):
        from nodes import NODE_CLASS_MAPPINGS as registry
        count={'30 秒':3,'60 秒':6}[duration]
        rows=[line.strip() for line in script.splitlines() if line.strip()]
        if len(rows) not in ((3,6) if count==3 else (6,)) or not subject.strip():
            raise ValueError('请填写共同场景和每镜提示词。30 秒需 3 行或 6 行，60 秒需 6 行')
        views=(view_a,view_b,view_c)
        if any(x.shape[0]!=1 for x in views):raise ValueError('请为每个机位各选一张图')
        cache=ROOT/'cache/storyboard/fixed-10s'
        if cache.resolve()!=cache or ROOT.stat().st_dev==Path('/').stat().st_dev:raise ValueError('请使用独立数据盘')
        cache.mkdir(mode=0o700,parents=True,exist_ok=True)
        progress=ProgressBar(count)
        paths=[];shots=[]
        for i in range(count):
            mm.throw_exception_if_processing_interrupted()
            img=views[i%3]
            start=time.monotonic()
            sampling=dict(n=1,num_inference_steps=4,seed=seed+i,guidance_scale=1.,true_cfg_scale=1.,vae_use_slicing=False,vae_use_tiling=False)
            params=dict(audio_mode='native',audio_flow_shift=3.,flow_shift=6.,long_video=False,latent_upscale=0.)
            args=dict(model=MODEL,prompt=subject.strip()+'\n'+rows[i],negative_prompt='',width=1344,height=768,fps=24,duration=10.,lora=turbo2_lora('FrameTurbo4'))
            spec=dict(version=1,anchor='both',image=digest(img.contiguous().cpu().numpy().tobytes()),shape=list(img.shape),args=args,
                      adapter_sha256=TURBO2['FrameTurbo4'][1],sampling=sampling,params=params)
            key=digest(json.dumps(spec,sort_keys=True).encode())
            record=cache/(key+'.json')
            source=None
            if reuse and record.is_file():
                try:
                    old=json.loads(record.read_text())
                    candidate=cache/old['file']
                    if candidate.resolve().parent==cache and candidate.name.startswith(key+'-') and candidate.is_file() and digest(candidate.read_bytes())==old['sha256'] and inspect(candidate,243)==243:
                        source=candidate
                except (OSError,ValueError,KeyError,StopIteration,subprocess.SubprocessError):
                    logging.warning('H3 单镜校验失败，将重新生成')
            hit=source is not None
            logging.info('H3 fixed shot %s/%s reuse=%s',i+1,count,hit)
            if not hit:
                sp=registry['VLLMOmniDiffusionSampling']().get_params(**sampling)[0]
                mp=registry['VLLMOmniMiniMaxH3Params']().get_params(**params)[0]
                video,=await registry['VLLMOmniGenerateVideo']().generate(url=BASE,**args,first_frame=img,last_frame=img,sampling_params=sp,model_params=mp)
                source=cache/(key+'-'+uuid.uuid4().hex[:10]+'.mp4')
                source.write_bytes(video.h3_native_mp4)
                del video
                if inspect(source,243)!=243:raise ValueError('原片帧数异常')
                save(record,dict(file=source.name,sha256=digest(source.read_bytes()),spec=spec))
            paths.append(source)
            shots.append(dict(index=i+1,view='A' if self.blend else 'ABC'[i%3],start_frame=i*240,frames=240,file=str(source.relative_to(ROOT)),
                              sha256=digest(source.read_bytes()),reused=hit,spec=spec,seconds=round(time.monotonic()-start,3)))
            progress.update_absolute(i+1)
        mm.throw_exception_if_processing_interrupted()
        master=cache/(uuid.uuid4().hex+'.mp4')
        try:
            assemble(paths,master,self.blend)
            payload=master.read_bytes()
        finally:master.unlink(missing_ok=True)
        result=InputImpl.VideoFromFile(io.BytesIO(payload))
        result.h3_native_mp4=payload
        result.h3_shots=dict(fps=24,duration=10*count,frames=count*240,audio_overlap_samples=6000,sample_rate=48000,shots=shots)
        if self.blend:
            result.h3_shots.update(composition='single',video_overlap_frames=3)
        return (result,)


class SingleView(FixedShots):
    blend=True
    @classmethod
    def INPUT_TYPES(cls):
        fields=super().INPUT_TYPES()['required']
        for k in ['view_a','view_b','view_c']:
            del fields[k]
        fields['subject'][1]['tooltip']='同一张图片约束每段首尾。建议写清外观、固定机位和持续的环境音。'
        fields['script'][1]['tooltip']='每 10 秒一行，30 秒取前三行，60 秒用六行。适合主体在原位置做小幅动作。'
        return {'required':{'image':('IMAGE',),**fields}}
    async def render(self,image,duration,subject,script,seed,reuse):
        return await super().render(image,image,image,duration,subject,script,seed,reuse)
