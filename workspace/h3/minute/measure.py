"""Audit delivered media, raw shots, source board and timings without rerunning inference."""
from common import *
import csv, re
import numpy as np
key='29'
old,original=board('28')
folder,current=board(key)
assert [s['images'] for s in original['scenes']]==[s['images'] for s in current['scenes']]
check_api(key)
job=read(jobs/'29.acceptance.json')
dest=Path(job['folder'])
assert dest.parent==video_root
project=read(dest/'shots.json')
assert project['board']==current
assert read(dest/'api.json')['prompt']==read(root/'workspace/comfy/29-api.json')['prompt']
assert project['scene_count']==4 and project['frames']==1440 and project['duration']==60
shots=project['shots']
assert len(shots)==12 and len(set(s['sha256'] for s in shots))==12
assert not any(s['reused'] for s in shots)
for clip in job['clips'].values():
    assert clip['decoded'] and clip['download_checked']
    assert int(clip['video']['nb_frames'])==1440 and abs(float(clip['audio']['duration'])-60)<.08
def luma(p):
    data=ff('-i',p,'-vf','scale=224:128,format=gray','-f','rawvideo','-')
    return np.frombuffer(data,dtype=np.uint8).reshape(-1,128,224).astype(np.int16)
def delta(a,b):
    return round(float(np.mean(np.abs(a-b))),3)
def rms(data):
    return round(10*np.log10(np.mean(data.astype(float)**2)+1e-12),2)
film=dest/'h3.mp4'
Y=luma(film)
assert len(Y)==1440
change=np.mean(np.abs(np.diff(Y,axis=0)),axis=(1,2))
pcm=np.frombuffer(ff('-i',film,'-vn','-ar','16000','-ac','2','-f','f32le','-'),'<f4').reshape(-1,2)
events=(logs/'29.events').read_text()
engine=[float(t) for t in re.findall(r'OmniTiming.*engine=([0-9.]+)s',events)]
assert len(engine)==events.count('steps=4')==12
metrics=[]
for i,shot in enumerate(shots):
    spec=shot['spec']
    assert shot['start_frame']==i*120 and shot['scene']==1+i//3
    assert spec['seed']==215260+i and spec['audio']=='native'
    assert spec['last']==(shots[i+1]['spec']['first'] if i%3!=2 else None)
    file=root/shot['file']
    assert file.resolve().parent==root/'cache/storyboard/camera-5s' and sha(file)==shot['sha256']
    native=luma(file)
    assert len(native)==124
    n=i*120
    avg=round(float(np.mean(change[n+5:n+118])),3)
    db=float(rms(pcm[i*80000:(i+1)*80000]))
    assert avg>.07 and db>-80
    stats=dict(shot=i+1,scene=1+i//3,seconds=5*i,seed=spec['seed'],engine=engine[i],
               motion=avg,raw_join=delta(last,native[0]) if i else None,
               transition='start' if not i else 'cut' if i%3==0 else 'guide',
               max_join=round(float(max(change[n-1:n+4])),3) if i else None,rms_dbfs=db)
    metrics.append(stats)
    last=native[-1]
with (out/'shots.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,metrics[0].keys());w.writeheader();w.writerows(metrics)
with (logs/'29-samples.csv').open() as f:
    samples=list(csv.reader(f))[1:]
assert {int(v[1]) for v in samples}=={5,6,8,9}
peak={k:round(max(float(s[2]) for s in samples if int(s[1])==k)/1024,2) for k in [5,6,8,9]}
data=dict(folder=str(dest),frames=len(Y),board=str(old),reused_board=str(folder),raw_clips=len(shots),times=metrics,
          engine=round(sum(engine),2),elapsed=job['elapsed_seconds'],peak_GiB=peak,peak_C=max(float(s[5]) for s in samples),
          lufs={name:q['levels']['LUFS'] for name,q in job['clips'].items()})
write(out/'metrics.json',data)
print(data,flush=True)
ff('-y','-i',film,'-vf','fps=1/2.5,scale=252:144,tile=6x4:padding=2','-frames:v','1',out/'overview.jpg')
for j in range(4):
    ff('-y','-ss',str(j*15),'-i',film,'-vf','fps=1,scale=252:144,tile=5x3:padding=2','-frames:v','1',out/f'scene-{j+1}.jpg')
