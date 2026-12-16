"""Three keyframes, sequential native H3 jobs, and a frame-accurate hard cut."""
from pathlib import Path
import datetime, hashlib, json, logging, os, subprocess, time, uuid
import folder_paths
import comfy.model_management as mm
from comfy.utils import ProgressBar
from h3_local import ROOT, MODEL, BASE

def save(path, data):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    tmp.replace(path)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def output():
    d=Path(folder_paths.get_output_directory()).resolve()
    if d!=ROOT/'outputs/h3/comfyui' or d.stat().st_dev==os.stat('/').st_dev:
        raise RuntimeError('请使用项目数据盘')
    return d

def media(tool,*args):
    return subprocess.check_output([ROOT/'bin'/tool,'-v','error',*args],timeout=300)

def inspect(path, minimum):
    streams=json.loads(media('ffprobe','-show_streams','-of','json',path))['streams']
    v=next(s for s in streams if s['codec_type']=='video')
    a=next(s for s in streams if s['codec_type']=='audio')
    if (v['width'],v['height'],v['r_frame_rate'])!=(1344,768,'24/1') or int(v['nb_frames'])<minimum or float(a['duration'])<minimum/24-.08:
        raise ValueError('音视频尺寸、帧率或时长不符合要求 '+str(path))
    media('ffmpeg','-nostdin','-xerror','-i',path,'-map','0:v','-map','0:a','-f','null','-')
    return int(v['nb_frames'])

class Plan:
    CATEGORY='H3 / 分镜'
    RETURN_TYPES=('H3_PLAN',)
    RETURN_NAMES=('三镜分镜',)
    OUTPUT_NODE=True
    FUNCTION='create'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'subject':('STRING',{'multiline':True,'tooltip':'三镜共用的主体、色彩和环境'}),
            'script':('STRING',{'multiline':True,'tooltip':'每行一镜，共三行。静态画面 | 动作与声音'}),
            'seed':('INT',{'default':121307,'min':0,'max':4294967292}),
            'gpu':(['7','2'],)},
            'hidden':{'prompt':'PROMPT','extra_pnginfo':'EXTRA_PNGINFO'}}
    def create(self,subject,script,seed,gpu,prompt=None,extra_pnginfo=None):
        from . import KleinStory
        rows=[[s.strip() for s in line.replace('｜','|').split('|')] for line in script.splitlines() if line.strip()]
        if len(rows)!=3 or not subject.strip() or any(len(row)!=2 or not all(row) for row in rows):
            raise ValueError('填写共同主体，并写三行剧本。每行格式为 画面 | 动作与声音')
        scenes=[subject.strip()+' '+rows[0][0]]+[row[0] for row in rows[1:]]
        motions=[subject.strip()+' '+row[1] for row in rows]
        board=KleinStory().create(*scenes,seed,'1344x768',gpu,prompt,extra_pnginfo)
        folder=output()/board['ui']['images'][0]['subfolder']
        meta=json.loads((folder/'result.json').read_text())
        plan=dict(folder=folder,images=board['result'],frames=meta['frames'],motions=motions,seed=seed)
        return {'ui':board['ui'],'result':(plan,)}

class Shots:
    turbo=False
    CATEGORY='H3 / 分镜'
    RETURN_TYPES=('H3_TAKES',)
    RETURN_NAMES=('三段原片',)
    FUNCTION='render'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'plan':('H3_PLAN',),'steps':('INT',{'default':50,'min':1,'max':80}),
                'reuse':('BOOLEAN',{'default':True,'tooltip':'画面、提示词和参数一致时复用校验通过的原片。做计时实验时请关闭。'})}}
    async def render(self,plan,steps,reuse):
        from nodes import NODE_CLASS_MAPPINGS as registry
        out=output()
        directory=out/'shorts'
        if directory.resolve()!=directory:raise ValueError('短片目录不能使用软链接')
        directory.mkdir(mode=0o700,exist_ok=True)
        folder=directory/plan['folder'].name
        folder.mkdir(mode=0o700)
        info=dict(board=str(plan['folder'].relative_to(out)),shots=[],state='started')
        for f in ['workflow.json','api.json']:
            src=plan['folder']/f
            if src.exists():(folder/f).write_bytes(src.read_bytes())
        cache=ROOT/'cache/storyboard/takes'
        cache.mkdir(mode=0o700,exist_ok=True)
        progress=ProgressBar(3)
        for i,(frame,img,motion) in enumerate(zip(plan['frames'],plan['images'],plan['motions']),1):
            mm.throw_exception_if_processing_interrupted()
            sampling=dict(n=1,num_inference_steps=steps,seed=plan['seed']+i,guidance_scale=1.,true_cfg_scale=1.,vae_use_slicing=False,vae_use_tiling=False)
            params=dict(audio_mode='native',audio_flow_shift=3.,flow_shift=12.,long_video=False,latent_upscale=0.)
            args=dict(model=MODEL,prompt=motion,negative_prompt='',width=1344,height=768,fps=24,duration=5.)
            spec=dict(version=1,frame=frame['sha256'],args=args,sampling=sampling,params=params)
            if self.turbo:
                from h3_local import turbo_lora
                args['lora']=turbo_lora()
                spec['adapter_sha256']='4c94278f9207209c193efd489e89c992d225e3fb3986c3658cf992c1e51f7b39'
            key=digest(json.dumps(spec,sort_keys=True).encode())
            record=cache/(key+'.json')
            path=folder/f'shot-{i:02}.mp4'
            info['state']='rendering '+str(i)
            save(folder/'timeline.json',info)
            start=time.monotonic()
            reused=False
            if reuse and record.is_file():
                try:
                    prev=json.loads(record.read_text())
                    source=(directory/prev['source']).resolve()
                    if source.is_relative_to(directory) and source.name==path.name and digest(source.read_bytes())==prev['sha256']:
                        inspect(source,120)
                        path.write_bytes(source.read_bytes())
                        reused=True
                except (OSError,KeyError,ValueError,StopIteration,subprocess.SubprocessError):
                    logging.warning('H3 镜头缓存无效，将重新生成')
            logging.info('H3 short %s shot %s/3 reuse=%s',folder.name,i,reused)
            if not reused:
                sp=registry['VLLMOmniDiffusionSampling']().get_params(**sampling)[0]
                mp=registry['VLLMOmniMiniMaxH3Params']().get_params(**params)[0]
                video,=await registry['VLLMOmniGenerateVideo']().generate(url=BASE,**args,first_frame=img,sampling_params=sp,model_params=mp)
                path.write_bytes(video.h3_native_mp4)
            frames=inspect(path,120)
            sha=digest(path.read_bytes())
            if not reused:save(record,dict(source=str(path.relative_to(directory)),sha256=sha))
            info['shots'].append(dict(file=path.name,sha256=sha,source_frames=frames,start_frame=(i-1)*120,frames=120,spec=spec,reused=reused,seconds=round(time.monotonic()-start,3)))
            save(folder/'timeline.json',info)
            progress.update_absolute(i)
        return (folder,)

def cut(folder):
    meta=json.loads((folder/'timeline.json').read_text())
    if len(meta['shots'])!=3:raise ValueError('镜头未齐')
    inputs=[]
    filters=[]
    for i,shot in enumerate(meta['shots']):
        path=folder/f'shot-{i+1:02}.mp4'
        if digest(path.read_bytes())!=shot['sha256']:raise ValueError('镜头文件已变化')
        inputs+=['-i',path]
        filters.extend([f'[{i}:v]trim=end_frame=120,setpts=N/(24*TB),setsar=1[v{i}]',
            f'[{i}:a]aresample=48000,aformat=channel_layouts=stereo,atrim=end_sample=240000,asetpts=N/SR/TB,loudnorm=I=-18:TP=-2:LRA=7,aresample=48000,apad,atrim=end_sample=240000,afade=t=in:d=0.04,afade=t=out:st=4.92:d=0.08[a{i}]'])
    filters.append('[v0][a0][v1][a1][v2][a2]concat=n=3:v=1:a=1[v][a]')
    master=folder/'h3.mp4'
    preview=folder/'h3-vscode.mp4'
    media('ffmpeg','-nostdin','-n','-xerror',*inputs,'-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[v]','-map','[a]','-c:v','libx264','-threads','4','-crf','16','-pix_fmt','yuv420p','-r','24','-c:a','aac','-b:a','192k','-movflags','+faststart',master)
    media('ffmpeg','-nostdin','-n','-i',master,'-c:v','copy','-c:a','libmp3lame','-b:a','192k','-movflags','+faststart',preview)
    for f in [master,preview]:
        if inspect(f,360)!=360:raise ValueError('合成帧数异常')
    meta.update(state='completed',frames=360,fps=24,duration=15)
    save(folder/'timeline.json',meta)

class Cut:
    CATEGORY='H3 / 分镜'
    RETURN_TYPES=()
    OUTPUT_NODE=True
    FUNCTION='assemble'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'takes':('H3_TAKES',)}}
    def assemble(self,takes):
        mm.throw_exception_if_processing_interrupted()
        cut(takes)
        return {'ui':{'images':[dict(filename='h3-vscode.mp4',subfolder=str(takes.relative_to(output())),type='output')],'animated':[True]}}


class TurboShots(Shots):
    turbo=True
    @classmethod
    def INPUT_TYPES(cls):
        fields=super().INPUT_TYPES()
        del fields['required']['steps']
        return fields
    async def render(self,plan,reuse):
        return await super().render(plan,8,reuse)

class TurboFrame:
    CATEGORY='H3 / 分镜'
    RETURN_TYPES=('VIDEO',)
    FUNCTION='render'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'first_frame':('IMAGE',),'prompt':('STRING',{'multiline':True}),
                'seed':('INT',{'default':1209,'min':0,'max':4294967295})},'optional':{'last_frame':('IMAGE',)}}
    async def render(self,first_frame,prompt,seed,last_frame=None):
        from nodes import NODE_CLASS_MAPPINGS as registry
        from h3_local import turbo_lora
        if not prompt.strip():raise ValueError('请填写动作和声音提示词')
        sp=registry['VLLMOmniDiffusionSampling']().get_params(seed=seed,n=1,num_inference_steps=8,guidance_scale=1.,true_cfg_scale=1.,vae_use_slicing=False,vae_use_tiling=False)[0]
        mp=registry['VLLMOmniMiniMaxH3Params']().get_params(audio_mode='native',audio_flow_shift=3.,flow_shift=12.,long_video=False,latent_upscale=0.)[0]
        return await registry['VLLMOmniGenerateVideo']().generate(url=BASE,model=MODEL,prompt=prompt,negative_prompt='',width=1344,height=768,fps=24,duration=5.,sampling_params=sp,model_params=mp,first_frame=first_frame,last_frame=last_frame,lora=turbo_lora())
