"""Check media, cache reuse, and camera joins before/after the identical fades."""
from pathlib import Path
import csv, hashlib, json, re, sys, subprocess
import numpy as np
root=Path(__file__).resolve().parents[3]
logs=root/'logs/h3/longform'
out=root/'outputs/h3/experiments/cast-20261215'
def read(file):
    return json.loads(file.read_text())
def ff(*args):
    return subprocess.check_output([root/'bin/ffmpeg','-nostdin','-v','error','-xerror',*args])
def luma(path):
    return np.frombuffer(ff('-i',path,'-vf','scale=336:192,format=gray','-f','rawvideo','-'),np.uint8).reshape(-1,192,336).astype(np.int16)
def delta(a,b):
    return round(float(np.mean(np.abs(a-b))),3)
def check(k):
    job=read(root/f'logs/comfy/accept-h3/{k}.acceptance.json')
    folder=Path(job['folder'])
    assert folder.parent==root/'outputs/h3/comfyui'
    shots=read(folder/'shots.json')['shots']
    assert len(shots)==3
    if k=='26cut':
        initial=read(Path(read(root/'logs/comfy/accept-h3/26.acceptance.json')['folder'])/'shots.json')['shots']
        assert [s['sha256'] for s in shots]==[s['sha256'] for s in initial]
        assert all(s['reused'] for s in shots)
        assert read(folder/'shots.json')['video_overlap_frames']==0
    else:
        assert [s['reused'] for s in shots]==[False,False,k=='27']
    trial='26' if k=='26cut' else k
    api=read(folder/'api.json')['prompt']
    browser=read(root/f'logs/comfy/{trial}-browser.json')
    assert api.keys()==browser.keys()
    for node in api:
        assert api[node]['inputs']==browser[node]['inputs'] and api[node]['class_type']==browser[node]['class_type']
    for clip in job['clips'].values():
        assert clip['decoded'] and clip['download_checked']
        assert int(clip['video']['nb_frames'])==360 and abs(float(clip['audio']['duration'])-15)<.08
    native=[]
    for i,s in enumerate(shots):
        path=root/s['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==s['sha256']
        assert s['spec']['last']==(shots[i+1]['spec']['first'] if k=='27' and i<2 else None)
        native.append(luma(path))
        assert len(native[-1])==124
    if k=='27':
        base=read(Path(read(root/'logs/comfy/accept-h3/26.acceptance.json')['folder'])/'shots.json')['shots']
        assert base[-1]['sha256']==shots[-1]['sha256']
        assert all(dict(s['spec'],last=None)==b['spec'] for s,b in zip(shots,base))
    events=(logs/f'{trial}.events').read_text()
    times=[float(x) for x in re.findall(r'OmniTiming.*engine=([0-9.]+)s',events)]
    assert len(times)==events.count('steps=4')==(3 if trial=='26' else 2)
    video=folder/'h3.mp4'
    Y=luma(video)
    assert len(Y)==360
    change=np.mean(abs(np.diff(Y,axis=0)),axis=(1,2))
    assert all(float(change[j:j+115].mean())>.1 for j in [4,124,244])
    sound=np.frombuffer(ff('-i',video,'-vn','-ar','16000','-ac','2','-f','f32le','-'),'<f4').reshape(-1,2)
    joins=[]
    for i,t in enumerate([5,10]):
        n=t*24
        audio=sound[t*16000-1600:t*16000+1600]
        joins.append(dict(time=t,raw_delta=delta(native[i][-1],native[i+1][0]),
            raw_delta_at_fade=delta(native[i][120],native[i+1][0]),
            peak_during_fade=round(float(change[n-1:n+4].max()),3),
            rms_dbfs=round(float(10*np.log10(np.mean(audio**2)+1e-12)),2)))
    with (out/f'{k}-motion.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['frame','seconds','mean_abs_luma_change'])
        w.writerows([i,round(i/24,5),round(float(v),4)] for i,v in enumerate(change,1))
    with (logs/f'{trial}-samples.csv').open() as f:
        samples=list(csv.reader(f))[1:]
    assert {int(v[1]) for v in samples}=={5,6,8,9}
    peaks={i:round(max(float(v[2]) for v in samples if int(v[1])==i)/1024,2) for i in [5,6,8,9]}
    metrics=dict(workflow=k,folder=str(folder),times=times,engine=round(sum(times),2),elapsed=job['elapsed_seconds'],
                 joins=joins,peak_GiB=peaks,peak_C=max(float(v[5]) for v in samples),
                 preview_lufs=job['clips']['h3-vscode.mp4']['levels']['LUFS'])
    if k=='26cut':
        metrics.update(original_measurement='26',remux_elapsed=metrics['elapsed'],
                       elapsed=read(out/'26.json')['elapsed'])
    (out/f'{k}.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2))
    ff('-y','-i',video,'-vf','fps=1,scale=280:160,tile=5x3:padding=2','-frames:v','1',out/f'{k}-overview.jpg')
    sel='+'.join(f'eq(n\\,{n+i})' for n in [120,240] for i in [-4,0,2,4,8])
    ff('-y','-i',video,'-vf',f'select={sel},scale=280:160,tile=5x2:padding=2','-frames:v','1',out/f'{k}-joins.jpg')
    print(metrics)
for idx in sys.argv[1:]:
    assert idx in ('26','27','26cut')
    check(idx)
