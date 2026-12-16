"""Three original H3 camera shots, with optional shared keyframes."""
from pathlib import Path
import io, json, logging, subprocess, tempfile, uuid
from comfy_api.latest import InputImpl
from h3_local import TURBO2
from .film import ROOT, MODEL, media, inspect, digest, save, mm, ProgressBar
from .turbo2 import FrameFour

def assemble(clips, dest, blend):
    args, filters = [], []
    for i, clip in enumerate(clips):
        args.extend(['-i', clip])
        # Use the spare frames for guided fades only. Unrelated camera angles cut directly.
        filters.append(f'[{i}:v]trim=end_frame=124,settb=1/24,setpts=N,setsar=1,format=yuv444p[v{i}]')
        samples = 246000 if i < 2 else 240000
        filters.append(f'[{i}:a]aformat=channel_layouts=stereo,loudnorm=I=-19:TP=-2:LRA=9,aresample=48000,apad,atrim=end_sample={samples},asetpts=N/SR/TB[a{i}]')
    if blend:
        filters.extend([
            '[v0][v1]xfade=transition=fade:duration=0.166667:offset=5[v01]',
            '[v01][v2]xfade=transition=fade:duration=0.166667:offset=10,trim=end_frame=360,format=yuv420p[v]'])
    else:
        for i in range(3):
            filters.append(f'[v{i}]trim=end_frame=120[cut{i}]')
        filters.append('[cut0][cut1][cut2]concat=n=3:v=1:a=0,format=yuv420p[v]')
    filters.extend([
        '[a0][a1]acrossfade=ns=6000:c1=qsin:c2=qsin[a01]',
        '[a01][a2]acrossfade=ns=6000:c1=qsin:c2=qsin,afade=t=in:d=0.04,afade=t=out:st=14.85:d=0.15[a]'])
    media('ffmpeg','-nostdin','-n','-xerror',*args,'-filter_complex_threads','2',
          '-filter_complex',';'.join(filters),'-map','[v]','-map','[a]','-r','24',
          '-c:v','libx264','-threads','4','-preset','veryfast','-crf','15','-pix_fmt','yuv420p',
          '-c:a','aac','-b:a','192k','-movflags','+faststart',dest)
    if inspect(dest,360)!=360:
        raise ValueError('成片帧数异常')

class CameraStory:
    CATEGORY='H3 / 分镜'
    RETURN_TYPES=('VIDEO',)
    FUNCTION='render'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'view_a':('IMAGE',),'view_b':('IMAGE',),'view_c':('IMAGE',),
            'mode':(['首尾衔接','独立首帧'],{'tooltip':'首尾衔接将第二、三张图作为上一镜的目标。末镜自由延续。独立首帧采用画面直切。'}),
            'subject':('STRING',{'multiline':True,'tooltip':'三镜共用的人物特征、场景、环境音。'}),
            'script':('STRING',{'multiline':True,'tooltip':'每行 5 秒，共三行。依次写从 A 到 B、从 B 到 C、从 C 自由延续的动作和声音。'}),
            'seed':('INT',{'default':121526,'min':0,'max':4294967293}),
            'reuse':('BOOLEAN',{'default':True,'tooltip':'按每段实际输入复用已校验的原片。关闭后全部重新推理。'})}}

    async def render(self,view_a,view_b,view_c,mode,subject,script,seed,reuse):
        rows=[s.strip() for s in script.splitlines() if s.strip()]
        if len(rows)!=3 or not subject.strip() or mode not in ('首尾衔接','独立首帧'):
            raise ValueError('请填写共同场景和三行镜头提示词')
        views=[view_a,view_b,view_c]
        if any(tuple(x.shape)!=(1,768,1344,3) for x in views):
            raise ValueError('请为每个镜头各选一张 1344 × 768 横屏图像')
        stamps=[digest(x.contiguous().cpu().numpy().tobytes()) for x in views]
        cache=ROOT/'cache/storyboard/camera-5s'
        if cache.resolve()!=cache or ROOT.stat().st_dev==Path('/').stat().st_dev:
            raise ValueError('请使用项目数据盘')
        cache.mkdir(mode=0o700,parents=True,exist_ok=True)
        if cache.stat().st_dev!=ROOT.stat().st_dev:
            raise ValueError('镜头缓存路径异常')
        progress=ProgressBar(3)
        clips,shots=[],[]
        for i,image in enumerate(views):
            mm.throw_exception_if_processing_interrupted()
            guide=mode=='首尾衔接' and i<2
            text=subject.strip()+'\n'+rows[i]
            spec=dict(version=1,model=MODEL,adapter=TURBO2['FrameTurbo4'][1],steps=4,flow_shift=6.,
                      audio='native',audio_flow_shift=3.,seed=seed+i,prompt=text,first=stamps[i],
                      last=stamps[i+1] if guide else None,frames=124,fps=24)
            key=digest(json.dumps(spec,sort_keys=True).encode())
            record=cache/(key+'.json')
            source=None
            if reuse and record.is_file():
                try:
                    prev=json.loads(record.read_text())
                    cand=cache/prev['file']
                    if (cand.resolve().parent==cache and cand.name.startswith(key+'-') and
                        prev['spec']==spec and digest(cand.read_bytes())==prev['sha256'] and inspect(cand,124)==124):
                        source=cand
                except (KeyError,TypeError,OSError,ValueError,StopIteration,subprocess.SubprocessError):
                    logging.warning('镜头缓存失效，将重新生成')
            hit=source is not None
            logging.info('H3 camera %d/3 guide=%s reuse=%s',i+1,guide,hit)
            if not hit:
                video,=await FrameFour().render(image,text,seed+i,views[i+1] if guide else None)
                source=cache/(key+'-'+uuid.uuid4().hex[:10]+'.mp4')
                source.write_bytes(video.h3_native_mp4)
                if inspect(source,124)!=124:
                    raise ValueError('原片帧数异常')
                save(record,dict(file=source.name,sha256=digest(source.read_bytes()),spec=spec))
            clips.append(source)
            shots.append(dict(index=i+1,start_frame=i*120,reused=hit,file=str(source.relative_to(ROOT)),
                              sha256=digest(source.read_bytes()),spec=spec))
            progress.update_absolute(i+1)
        mm.throw_exception_if_processing_interrupted()
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            dest=Path(tmp)/'film.mp4'
            assemble(clips,dest,mode=='首尾衔接')
            payload=dest.read_bytes()
        video=InputImpl.VideoFromFile(io.BytesIO(payload))
        video.h3_native_mp4=payload
        video.h3_shots=dict(fps=24,duration=15,frames=360,mode=mode,shots=shots,
                            video_overlap_frames=4 if mode=='首尾衔接' else 0,audio_overlap_samples=6000,sample_rate=48000)
        return (video,)
