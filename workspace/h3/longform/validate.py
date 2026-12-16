import ast,hashlib,json,re,sqlite3,subprocess,sys
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'tmp/comfy'))
from check import call
logs=root/'logs/h3/longform'
idx=sys.argv[1]
expected={'20':30,'21':60,'25':30}[idx.removesuffix('pair')]
def read(p):return json.loads(p.read_text())
d=read(root/f'logs/comfy/accept-h3/{idx}.acceptance.json')
folder=Path(d['folder'])
manifest=read(folder/'continuation.json')
assert manifest['duration']==expected and manifest['frames']==expected*24
assert manifest['aligned']==manifest['native_frames']
assert call('/api/jobs/'+d['prompt_id'])['status']=='completed'
with sqlite3.connect('file:'+str(root/'workspace/comfy/private/h3-history.sqlite3')+'?mode=ro',uri=True) as db:
    assert db.execute('SELECT count(*) FROM clips WHERE id=?',(d['prompt_id'],)).fetchone()==(1,)
ref=read(root/f'logs/comfy/{idx.removesuffix("pair")}-browser.json')
job=read(folder/'api.json')['prompt']
for k in ref:
    assert ref[k]['class_type']==job[k]['class_type'] and ref[k]['inputs']==job[k]['inputs']
events=(logs/f'{idx}.events').read_text()
windows=manifest['windows']
assert len(windows)==expected//5
for j,w in enumerate(windows,1):
    marker=f"continuation window {j}/{len(windows)}: frames [{w['start']}, {w['end']}), hidden overlap {w['hidden']}"
    assert marker in events,marker
assert 'steps=4' in events
engine,=re.findall(r'OmniTiming.*engine=([0-9.]+)s',events)
for c in d['clips'].values():
    assert c['decoded'] and c['download_checked'] and int(c['video']['nb_frames'])==expected*24
    assert abs(float(c['audio']['duration'])-expected)<.08
def ff(*a):
    return subprocess.check_output([root/'bin/ffmpeg','-nostdin','-v','error','-xerror',*a])
f=folder/'h3.mp4'
ff('-i',folder/'h3-native.mp4','-map','0:v','-map','0:a','-f','null','-')
# Inspect small decoded luma frames for abrupt motion, without modifying the source.
Y=np.frombuffer(ff('-i',f,'-vf','scale=224:128,format=gray','-f','rawvideo','-'),dtype=np.uint8).reshape(-1,128,224)
assert len(Y)==expected*24
mae=np.mean(np.abs(np.diff(Y.astype(np.int16),axis=0)),axis=(1,2))
audio=np.frombuffer(ff('-i',f,'-vn','-ar','16000','-ac','2','-f','f32le','-'),dtype='<f4').reshape(-1,2).astype(float)
def db(a):return float(round(10*np.log10(np.mean(a*a)+1e-13),2))
joints=[]
for w in windows[1:]:
    i=w['visible'];t=i/24;n=round(t*16000)
    around=mae[i-13:i+11]
    joints.append(dict(frame=i,seconds=round(t,3),mae=round(float(mae[i-1]),3),local_max=round(float(around.max()),3),
        before_db=db(audio[n-1600:n]),after_db=db(audio[n:n+1600]),center_db=db(audio[n-320:n+320])))
durations=[db(audio[i*16000:(i+1)*16000]) for i in range(expected)]
checks=dict(workflow=idx,folder=str(folder),seconds=expected,elapsed=d['elapsed_seconds'],engine=float(engine),windows=len(windows),
    native_frames=manifest['native_frames'],boundaries=joints,mean_change=round(float(mae.mean()),3),p99_change=round(float(np.percentile(mae,99)),3),
    max_change_frame=int(mae.argmax())+1,quietest_second_db=min(durations),audio_db=durations,
    raw_lufs=d['clips']['h3.mp4']['levels']['LUFS'],preview_lufs=d['clips']['h3-vscode.mp4']['levels']['LUFS'],
    image_sha256=hashlib.sha256((root/'workspace/comfy/input'/job['5']['inputs']['image']).read_bytes()).hexdigest())
ff('-y','-i',f,'-vf',f'fps=1/2.5,scale=280:160,tile=4x{expected//10}:padding=2','-frames:v','1',folder/'overview.jpg')
sel='+'.join(f"eq(n\\,{e['frame']+shift})" for e in joints for shift in [-3,-1,0,2])
ff('-y','-i',f,'-vf',f'select={sel},scale=224:128,tile=4x{len(joints)}:padding=2','-frames:v','1',folder/'boundaries.jpg')
for dest in (folder/'continuity.json',logs/f'{idx}.metrics.json'):
    dest.write_text(json.dumps(checks,indent=2,ensure_ascii=False,allow_nan=False))
print(idx,folder,checks['elapsed'],checks['engine'],checks['quietest_second_db'],checks['p99_change'],max(j['mae'] for j in joints))
