import csv, hashlib, json, re, subprocess, sys
from pathlib import Path
import numpy as np
root=Path.cwd()
media=root/'outputs/h3/comfyui'
out=root/'outputs/h3/experiments/angles-20261215'
jobs=root/'logs/comfy/accept-h3'
logs=root/'logs/h3/longform'
def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False))
def ff(*args):return subprocess.check_output([root/'bin/ffmpeg','-nostdin','-v','error','-xerror','-threads','3',*args])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def board(k):
    history=read(jobs/(k+'.history.json'))
    assert history['status']['status_str']=='success'
    f=media/history['outputs']['2']['images'][0]['subfolder']
    m=read(f/'board.json')
    for i,h in enumerate(x for s in m['scenes'] for x in s['images']):
        assert h==sha(f/f'frame-{i+1:02}.png')
    if 'profile' in m:assert sha(f/'profile.png')==m['profile_sha256']
    msgs=history['status']['messages']
    return m,round((msgs[-1][-1]['timestamp']-msgs[0][-1]['timestamp'])/1000,3)
def gray(p):
    return np.frombuffer(ff('-i',p,'-vf','scale=168:96,format=gray','-f','rawvideo','-'),np.uint8).reshape(-1,96,168).astype(np.int16)
def sound(p):
    return np.frombuffer(ff('-i',p,'-vn','-ar','16000','-ac','1','-f','f32le','-'),'<f4').astype(float)
def levels(p,n):
    a=sound(p)
    assert abs(len(a)/16000-5*n)<.08
    rms=10*np.log10(np.mean(a[:80000*n].reshape(n,80000)**2,axis=1)+1e-12)
    assert min(rms)>-65
    return np.round(rms,2).tolist()
def validate():
    trials={}
    for name in ['30','30b']:
        d,t=board(name)
        s,u=board(name+'single')
        assert d['sha256']==s['sha256'] and 'profile' in d and 'profile' not in s
        for k in ('prompts','seeds'):assert d['scenes'][0][k]==s['scenes'][0][k]
        trials[name]=dict(single=u,dual=t)
    pool,elapsed=board('30c')
    pick,pick_time=board('30final')
    active,wall=board('31')
    refs=pool['scenes'][2]['images']
    for b in [pick,active]:
        assert len(b['scenes'])==1 and b['scenes'][0]['reused'] and b['scenes'][0]['images']==refs
        assert b['profile_sha256']==pool['profile_sha256']
    job=read(jobs/'31.acceptance.json')
    clip=Path(job['folder'])
    for x in job['clips'].values():
        assert x['decoded'] and x['download_checked'] and int(x['video']['nb_frames'])==360
    plan=read(clip/'shots.json')
    assert plan['mode']=='独立首帧' and plan['video_overlap_frames']==0
    assert len(plan['shots'])==3
    for i,s in enumerate(plan['shots']):
        assert s['spec']['seed']==215263+i and s['spec']['last'] is None and not s['reused']
        assert sha(root/s['file'])==s['sha256']
    engine=[float(t) for t in re.findall(r'OmniTiming.*engine=([0-9.]+)s',(logs/'31.events').read_text())]
    assert len(engine)==3
    rows=list(csv.reader((logs/'31-samples.csv').read_text().splitlines()))[1:]
    assert {int(r[1]) for r in rows}=={5,6,8,9}
    orig=Path(read(jobs/'29.acceptance.json')['folder'])
    assert sha(orig/'h3.mp4')==read(orig/'validation.json')['clips']['h3.mp4']['sha256']
    index=out/'edit-path.txt'
    if not index.exists():
        path=subprocess.check_output([root/'bin/h3-recut',orig.name,clip.name,'--scene','2'],text=True).strip()
        index.write_text(path+'\n')
    edit=Path(index.read_text().strip())
    assert read(edit/'edit.json')['scenes'][1]['source']==clip.name
    a,b,c=[gray(p/'h3.mp4') for p in (orig,clip,edit)]
    assert len(a)==len(c)==1440 and len(b)==360
    a[360:720]=b
    error=np.mean(np.abs(c-a),axis=(1,2))
    assert error.max()<4
    signal=sound(orig/'h3.mp4')[:960000]
    signal[240000:480000]=sound(clip/'h3.mp4')[:240000]
    actual=sound(edit/'h3.mp4')[:960000]
    corrs=[round(float(np.corrcoef(x,y)[0,1]),5) for x,y in zip(signal.reshape(4,-1),actual.reshape(4,-1))]
    assert min(corrs)>.90
    metrics=dict(clip=str(clip),edit=str(edit),trials=trials,batch=elapsed,selection=pick_time,seconds=wall,engine=engine,
        peak_GiB=round(max(float(r[2]) for r in rows)/1024,2),peak_C=max(float(r[5]) for r in rows),
        shot_dbfs=levels(clip/'h3.mp4',3),full_dbfs=levels(edit/'h3.mp4',12),audio_corr=corrs,max_frame_error=round(float(error.max()),3))
    write(out/'metrics.json',metrics)
    print(metrics)
if __name__=='__main__':validate()
