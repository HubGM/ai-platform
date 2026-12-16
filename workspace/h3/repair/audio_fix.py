"""Lift existing quiet audio locally while stream-copying the original video."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'review'))
from metrics import ROOT,ff,LIMITS
from review import resolve

def lift(samples,gain):
    if not 1<=gain<=18:
        raise ValueError('增益上限须在 1–18 dB')
    block=4800
    n=len(samples)//block
    rms=np.sqrt(np.mean(samples[:n*block].astype(np.float64).reshape(n,block,2)**2,axis=(1,2)))
    low=rms<=10**(LIMITS['silent_dbfs']/20)
    changes=np.flatnonzero(np.diff(np.r_[False,low,False])).reshape(-1,2)
    fixed=samples.copy()
    events=[]
    for a,b in changes:
        if b-a<10:
            continue
        clip=fixed[a*block:b*block]
        peak=float(np.max(np.abs(clip)))
        if peak<1e-5:
            continue
        mult=min(10**(gain/20),.86/peak)
        if mult<=1:
            continue
        ramp=np.linspace(0,1,block,dtype=np.float32)
        envelope=np.ones(len(clip),np.float32)
        envelope[:block]=ramp
        envelope[-block:]=ramp[::-1]
        clip*=(1+(mult-1)*envelope[:,None])
        events.append(dict(start=float(a/10),end=float(b/10),gain_db=round(float(20*np.log10(mult)),3)))
    return fixed,events

def video_hash(path):
    return ff('-i',path,'-map','0:v:0','-c:v','copy','-f','hash','-hash','sha256','-').decode().strip()

def process(film,gain,folder):
    if (folder.resolve()!=folder or folder.parent!=ROOT/'tmp/storyboard' or folder.stat().st_dev!=ROOT.stat().st_dev
        or ROOT.stat().st_dev==Path('/').stat().st_dev):
        raise ValueError('请使用项目盘临时目录')
    src=resolve('film',film)/'h3.mp4'
    meta=json.loads(subprocess.check_output([ROOT/'bin/ffprobe','-v','error','-show_streams','-of','json',src],timeout=20))
    video=next(s for s in meta['streams'] if s['codec_type']=='video')
    audio=next((s for s in meta['streams'] if s['codec_type']=='audio'),None)
    if not audio:
        raise ValueError('缺少音轨，无法提升音量')
    duration=float(video['duration'])
    if (not 0<duration<=65 or audio['channels']!=2 or audio['sample_rate']!='48000' or
        abs(float(video.get('start_time',0))-float(audio.get('start_time',0)))>.02 or
        abs(duration-float(audio['duration']))>.08):
        raise ValueError('需要音画对齐、65 秒以内、48 kHz 双声道的 H3 成片')
    raw=ff('-i',src,'-map','0:a:0','-t',str(duration),'-f','f32le','-')
    samples=np.frombuffer(raw,'<f4').reshape(-1,2)
    fixed,events=lift(samples,gain)
    if not events:
        raise ValueError('没有可提升的连续低电平片段，静音无法凭空恢复。原片未改动。')
    target=folder/'candidate.mp4'
    subprocess.run([ROOT/'bin/ffmpeg','-nostdin','-v','error','-n','-i',src,'-f','f32le','-ar','48000','-ac','2',
        '-i','pipe:0','-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','256k',
        '-movflags','+faststart',target],input=fixed.tobytes(),check=True,timeout=150)
    original=video_hash(src)
    if video_hash(target)!=original:
        raise ValueError('视频流发生改变')
    print(json.dumps(dict(source=src.parent.name,video=original,intervals=events,
                          candidate=hashlib.sha256(target.read_bytes()).hexdigest()),indent=2))

if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('film')
    parser.add_argument('gain',type=int)
    parser.add_argument('folder',type=Path)
    process(**vars(parser.parse_args()))
