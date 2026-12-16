"""CPU measurements for local H3 assets. Uniform thresholds are review hints."""
import hashlib
import json
import subprocess
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
MEDIA = ROOT / 'outputs/h3/comfyui'
REV = '1.0'
LIMITS = dict(similarity=0.90, low_contrast=8, extreme_fraction=0.95,
              still_delta=0.12, still_s=1.0, silent_dbfs=-60, silent_s=1.0,
              flat_s=0.25, peak_rail=0.999, rail_fraction=0.001)


def read(path):
    if path.resolve() != path:
        raise ValueError('请使用本地项目文件')
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grid_similarity(a, b):
    # Block SSIM with 8 x 8 non-overlapping tiles at 112 x 64.
    u,v = [x.astype(float).reshape(8,8,14,8).transpose(0,2,1,3).reshape(-1,64) for x in (a,b)]
    x,y = u.mean(1),v.mean(1)
    cov = (u*v).mean(1) - x*y
    c1,c2 = (255*.01)**2,(255*.03)**2
    value = ((2*x*y+c1)/(x*x+y*y+c1)) * ((2*cov+c2)/(u.var(1)+v.var(1)+c2))
    return float(value.mean())


def board_stats(folder):
    meta = read(folder/'board.json')
    if not 1 <= len(meta['scenes']) <= 4:
        raise ValueError('仅支持 1–4 场的角色分镜')
    groups,rows = {},[]
    for i,scene in enumerate(meta['scenes']):
        if len(scene['images']) != 3:
            raise ValueError('每场必须有三幅分镜')
        flags,imgs,details = [],[],[]
        for j,digest in enumerate(scene['images']):
            path = folder/f'frame-{3*i+j+1:02}.png'
            if path.resolve()!=path or sha(path)!=digest:
                raise ValueError('分镜文件与记录哈希不同，请检查 '+path.name)
            with Image.open(path) as im:
                if im.size!=(1344,768):
                    raise ValueError('分镜尺寸不符 '+path.name)
                y=im.convert('L')
                a=np.asarray(y.resize((336,192)))
                imgs.append(np.asarray(y.resize((112,64),Image.Resampling.BICUBIC)))
            dev=float(a.std())
            extreme=float(np.mean((a<=4)|(a>=251)))
            if dev<LIMITS['low_contrast'] or extreme>=LIMITS['extreme_fraction']:
                flags.append(f'第 {j+1} 镜亮度异常')
            details.append(dict(sha256=digest,std=round(dev,2),extreme=round(extreme,4)))
        pairs=[]
        for a,b in combinations(range(3),2):
            score=grid_similarity(imgs[a],imgs[b])
            pairs.append(dict(a=a+1,b=b+1,similarity=round(score,5)))
            if score>=LIMITS['similarity']:
                flags.append(f'第 {a+1}、{b+1} 镜构图相近')
        # Comparing unrelated scenes would reward changes in subject rather than camera variety.
        key=tuple(scene['prompts'])
        groups.setdefault(key,[]).append(i)
        rows.append(dict(index=i+1,seed=scene['seeds'][0],flags=flags,images=details,pairs=pairs,
                         closest=max(x['similarity'] for x in pairs),rank=None,alternatives=1))
    for ids in groups.values():
        if len(ids)<2:continue
        keys=lambda i:(sum('亮度' in f for f in rows[i]['flags']),len(rows[i]['flags']),rows[i]['closest'])
        order=sorted(ids,key=keys)
        for i in order:
            rows[i].update(rank=1+sum(keys(j)<keys(i) for j in ids),alternatives=len(ids),group=ids[0]+1)
    return dict(role=meta['name'],rows=rows)


def longest(mask):
    transitions=np.diff(np.r_[0,np.asarray(mask,dtype=np.int8),0])
    starts=np.flatnonzero(transitions==1)
    if not len(starts):return 0,0
    spans=np.flatnonzero(transitions==-1)-starts
    i=spans.argmax()
    return int(starts[i]),int(spans[i])


def shot_stats(y,pcm,fps,start):
    flags=[]
    def interval(mask,frequency,limit,label,extra=0):
        offset,n=longest(mask)
        span=(n+extra if n else 0)/frequency
        if span>=limit:
            flags.append(f'{label} {start+offset/frequency:.2f}–{start+offset/frequency+span:.2f} 秒')
        return round(span,3)
    frames=y.reshape(len(y),-1)
    d=np.abs(np.diff(frames.astype(np.int16),axis=0)).mean(axis=1)
    still=interval(d<=LIMITS['still_delta'],fps,LIMITS['still_s'],'疑似定帧',1)
    flat=interval(((frames<=4)|(frames>=251)).mean(axis=1)>=LIMITS['extreme_fraction'],fps,LIMITS['flat_s'],'近黑或近白画面')
    stats=dict(still_s=still,flat_s=flat,delta=round(float(d.mean()),4) if len(d) else 0,
               rms_dbfs=None,peak_dbfs=None,silent_s=None,rail_fraction=None,flags=flags)
    if pcm is None or not len(pcm):
        flags.append('无音频样本')
        return stats
    # Consecutive 100 ms windows, both channels. Do not let phase cancellation cause false silence.
    pcm=pcm.astype(np.float64)
    power=pcm**2
    n=len(pcm)//4800
    rms=10*np.log10(power[:n*4800].reshape(n,4800,2).mean(axis=(1,2))+1e-12) if n else np.array([])
    silent=interval(rms<=LIMITS['silent_dbfs'],10,LIMITS['silent_s'],'持续低电平')
    rail=float(np.mean(np.abs(pcm)>=LIMITS['peak_rail']))
    if rail>=LIMITS['rail_fraction']:flags.append('高电平样本密集')
    stats.update(rms_dbfs=round(float(10*np.log10(power.mean()+1e-12)),2),
                 peak_dbfs=round(float(20*np.log10(max(1e-6,np.abs(pcm).max()))),2),
                 silent_s=silent,rail_fraction=round(rail,6))
    return stats


def ff(*args):
    return subprocess.check_output([ROOT/'bin/ffmpeg','-nostdin','-v','error','-xerror','-threads','3',
                                    '-filter_threads','2',*args],timeout=180)


def video_stats(path,manifest=None):
    info=json.loads(subprocess.check_output([ROOT/'bin/ffprobe','-v','error','-show_streams','-of','json',path],timeout=20))
    video=next((s for s in info['streams'] if s['codec_type']=='video'),None)
    audio=next((s for s in info['streams'] if s['codec_type']=='audio'),None)
    if not video:raise ValueError('缺少视频轨')
    fps=float(Fraction(video['r_frame_rate']))
    duration=float(video['duration'])
    if not (0<duration<=65 and 1<=fps<=60 and video['width']*video['height']<=4096*2160):
        raise ValueError('仅支持不超过 65 秒的 H3 短片')
    y=np.frombuffer(ff('-i',path,'-map','0:v:0','-vf','scale=168:96:flags=area,format=gray',
                       '-fps_mode','passthrough','-frames:v','4000','-f','rawvideo','-'),np.uint8).reshape(-1,96,168)
    if not len(y):raise ValueError('视频没有可解码画面')
    issues=[]
    if abs(len(y)/fps-duration)>1/fps or int(video.get('nb_frames',len(y)))!=len(y):
        issues.append('解码帧数与时长不符')
    pcm=None
    if audio:
        pcm=np.frombuffer(ff('-i',path,'-map','0:a:0','-t','66','-ac','2','-ar','48000','-f','f32le','-'),'<f4').reshape(-1,2)
        if abs(len(pcm)/48000-duration)>.08:issues.append('音视频长度相差超过 80 毫秒')
        if abs(float(audio.get('start_time',0))-float(video.get('start_time',0)))>.08:issues.append('音视频起点不一致')
    else:issues.append('缺少音轨')
    cuts=[0]
    if manifest:
        cuts=[s['start_frame'] for s in manifest['shots']]
        if (not cuts or cuts[0]!=0 or not all(type(n)==int for n in cuts) or sorted(set(cuts))!=cuts
            or cuts[-1]>=len(y) or fps!=manifest['fps'] or manifest['frames']!=len(y)):
            issues.append('镜头记录与视频不匹配，已按整片检测')
            cuts=[0]
    rows=[]
    for i,(a,b) in enumerate(zip(cuts,cuts[1:]+[len(y)])):
        segment=None if pcm is None else pcm[round(48000*a/fps):round(48000*b/fps)]
        stats=shot_stats(y[a:b],segment,fps,a/fps)
        rows.append(dict(index=i+1,start=round(a/fps,4),end=round(b/fps,4),**stats))
    return dict(fps=fps,frames=len(y),duration=duration,has_audio=audio is not None,issues=issues,
                size=[video['width'],video['height']],sha256=sha(path),rows=rows)


def film_stats(folder):
    path=folder/'h3.mp4'
    if path.resolve()!=path:raise ValueError('原片路径不符')
    m=folder/'shots.json'
    return video_stats(path,read(m) if m.is_file() else None)
