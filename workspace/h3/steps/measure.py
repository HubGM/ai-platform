"""Quality diagnostics for the two paper-boat prompts. No externally hosted metrics."""
import csv, hashlib, json, re, sys, subprocess, statistics
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import ndimage
from bench import ROOT, HLOG, read, sha, save
def ff(*args):
    return subprocess.check_output([ROOT/'bin/ffmpeg','-nostdin','-hide_banner','-nostats','-threads','3',*args],stderr=subprocess.STDOUT).decode()
def raw(f,*args):
    return subprocess.check_output([ROOT/'bin/ffmpeg','-nostdin','-v','error','-xerror','-threads','3','-i',f,*args,'-'])
def media(f):
    detail=json.loads(subprocess.check_output([ROOT/'bin/ffprobe','-v','error','-of','json','-show_entries','stream=codec_type,codec_name,duration,width,height,nb_frames,r_frame_rate,sample_rate,channels',f]))['streams']
    v=next(x for x in detail if x['codec_type']=='video')
    a=next(x for x in detail if x['codec_type']=='audio')
    assert (v['width'],v['height'],v['r_frame_rate'],int(v['nb_frames']))==(1344,768,'24/1',124)
    assert abs(float(v['duration'])-float(a['duration']))<.08 and a['channels']==2
    return v,a
def motion(f):
    frames=np.frombuffer(raw(f,'-an','-vf','scale=336:192:flags=area','-pix_fmt','rgb24','-f','rawvideo'),dtype='u1').reshape((-1,192,336,3))
    assert len(frames)==124
    points=[]
    for frame in frames:
        r,g,b=frame.astype('i2').transpose(2,0,1)
        yellow=(r>155)&(g>100)&(r-b>85)&(g-b>56)&(g<r+14)
        mask,n=ndimage.label(yellow,structure=np.ones((3,3)))
        if not n:continue
        idx=np.argmax(np.bincount(mask.ravel())[1:])+1
        y,x=np.where(mask==idx)
        if len(x)<150:continue
        _,vec=np.linalg.eigh(np.cov(np.stack((x,y))))
        points.append([x.mean(),y.mean(),len(x),np.arctan2(vec[1,-1],vec[0,-1])])
    out={'tracked':len(points)}
    if len(points)==124:
        x,y,area,theta=np.array(points).T
        deg=np.degrees(np.unwrap(theta*2)/2)
        def displacement(a):return float(np.median(a[-6:])-np.median(a[:6]))
        out.update(dx_pct=round(displacement(x)/3.36,2),area_ratio=round(float(area.max()/area.min()),3),
                   turn_deg=round(displacement(deg),1),jump_pct=round(float(np.hypot(np.diff(x),np.diff(y)).max()/3.36),2))
    diff=np.abs(np.diff(frames.astype('i2'),axis=0)).mean(axis=(1,2,3))
    out.update(frame_diff=round(float(diff.mean()),3),max_diff=round(float(diff.max()),3))
    return out
def sound(f):
    vol=ff('-i',f,'-vn','-af','ebur128','-f','null','-')
    lufs=float(re.findall(r'I:\s+([-0-9.]+) LUFS',vol)[-1])
    pcm=np.frombuffer(raw(f,'-vn','-ac','2','-ar','32000','-f','f32le'),dtype='<f4')
    assert len(pcm)>32000*10 and np.isfinite(pcm).all()
    rms=np.sqrt((pcm[:len(pcm)//1280*1280].reshape(-1,1280)**2).mean(1))
    return dict(lufs=lufs,peak_db=round(float(20*np.log10(abs(pcm).max()+1e-12)),2),loudest_20ms=round(int(rms.argmax())*.02,2))
def gpu(path):
    readings=defaultdict(list)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            readings[float(row['seconds'])].append([float(row[k]) for k in ('power_W','mem_MiB','util_pct','temp_C','sm_MHz')])
    t=np.array(list(readings))
    samples=np.array(list(readings.values()))
    assert samples.shape[1]==4 and np.all(np.diff(t)>0)
    watts=samples[:,:,0].sum(1)
    return dict(samples=len(t),max_gap_s=round(float(np.diff(t).max()),3),max_mib=int(samples[:,:,1].max()),max_temp=int(samples[:,:,3].max()),
                mean_w=round(float(watts.mean()),1),sample_wh=None if np.diff(t).max()>6 else round(float(np.sum((watts[1:]+watts[:-1])*.5*np.diff(t))/3600),2))
def assess(folder,res):
    d=folder/res['case']
    f=ROOT/res['output']/'h3.mp4'
    assert sha(f)==res['sha256']
    job=read(d/'input.json')['prompt']
    assert job==read(f.parent/'api.json')['prompt']
    frame=ROOT/'workspace/comfy/input'/job['5']['inputs']['image']
    video,audio=media(f)
    preview=f.parent/'h3-vscode.mp4'
    media(preview)
    sim=ff('-i',f,'-i',frame,'-lavfi','[0:v]trim=end_frame=1,format=yuv444p[x];[1:v]format=yuv444p[y];[x][y]ssim=shortest=1','-f','null','-')
    ssim=float(re.search(r'All:([0-9.]+)',sim)[1])
    ff('-v','error','-y','-i',f,'-vf','select=eq(n\\,0)+eq(n\\,24)+eq(n\\,48)+eq(n\\,72)+eq(n\\,96)+eq(n\\,123),scale=224:128,tile=6x1:padding=3:color=white','-frames:v','1',d/'contact.jpg')
    result=dict(**res,first_ssim=ssim,frame_sha=sha(frame),motion=motion(f),audio=sound(f),preview=sound(preview),gpu=gpu(d/'gpu.csv'),video_stream=video,audio_stream=audio)
    save(d/'metrics.json',result)
    return result
def main(folder):
    manifest=read(folder/'manifest.json')
    rows=[]
    for r in manifest['results']:
        if r['case']=='warmup':continue
        p=folder/r['case']/'metrics.json'
        row=read(p) if p.exists() and '--refresh' not in sys.argv else assess(folder,r)
        rows.append(row)
        print(row['case'],row['engine_s'],row['first_ssim'],row['motion'],row['audio'],row['gpu'])
    if len(rows)!=6:return
    assert all(x['pid']==rows[0]['pid'] for x in rows)
    for i in [1,2]:
        prompts=[read(folder/f's{i}-{n}'/'input.json')['prompt'] for n in (50,30,20)]
        for p in prompts:p['1']['inputs'].pop('num_inference_steps')
        assert prompts[0]==prompts[1]==prompts[2]
    metrics={}
    for n in [50,30,20]:
        pair=[x for x in rows if x['steps']==n]
        assert {x['shot'] for x in pair}=={1,2}
        m={k:round(statistics.mean(x[k] for x in pair),3) for k in ('elapsed_s','engine_s')}
        m.update(speedup=round(metrics.get(50,m)['elapsed_s']/m['elapsed_s'],3),mean_wh=None if any(x['gpu']['sample_wh'] is None for x in pair) else round(statistics.mean(x['gpu']['sample_wh'] for x in pair),2))
        metrics[n]=m
    save(folder/'metrics.json',dict(mean=metrics,runs=rows))
    with (folder/'summary.csv').open('w') as f:
        table=[dict(**{k:x[k] for k in ('case','shot','seed','steps','engine_s','elapsed_s','first_ssim')},**x['motion'],**x['audio'],**x['gpu'],output=x['output']) for x in rows]
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(metrics)
if __name__=='__main__':
    folder=ROOT/'outputs/h3/experiments'/(ROOT/'logs/h3/steps/latest').read_text().strip()
    main(folder)
