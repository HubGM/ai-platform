"""One-time end-to-end acceptance via the running personal ComfyUI queue."""
import sys,os,subprocess,hashlib,json,time,fcntl,traceback,sqlite3,re
from pathlib import Path
root=Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0,str(root/'tmp/comfy'))
from check import call,parse
from worker import ready,idle
log=root/'logs/storyboard'
history=root/'logs/comfy/accept-h3'
out=root/'outputs/h3/comfyui'
lock=(root/'locks/storyboard-test.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
deadline=time.monotonic()+24*3600
def note(state,**kwargs):
    payload=dict(state=state,**kwargs)
    print(time.strftime('%F %T'),payload,flush=True)
    temp=log/'test.tmp'
    temp.write_text(json.dumps(dict(**payload,updated_epoch=time.time()),ensure_ascii=False,indent=2))
    temp.replace(log/'test.json')
def load(p):return json.loads(p.read_text())
def wait_until(condition,reason,seconds=30):
    note(reason)
    while time.monotonic()<deadline:
        if condition():return
        time.sleep(seconds)
    raise TimeoutError(reason)
def run(args,**kw):return subprocess.run(args,check=True,**kw)
def available(idx):
    try:
        if any(call('/api/queue').values()):return False
        idle('7')
        if idx=='08':
            if subprocess.check_output(['ss','-ltnH','sport = :8091']):return False
            run(['bin/with-platform-env','python','-B','workspace/h3/preflight.py','--require-model','--gpus','5,6,8,9'],capture_output=True)
        return True
    except (OSError,subprocess.CalledProcessError,RuntimeError):return False
def submit(idx):
    spec=load(root/f'workspace/comfy/{idx}-api.json')['prompt']
    browser=load(root/f'logs/comfy/{idx}-browser.json')
    assert spec.keys()==browser.keys() and all(spec[k]['inputs']==browser[k]['inputs'] for k in spec)
    submit=history/(idx+'.submit.json')
    if not submit.exists():wait_until(lambda:available(idx),'waiting for idle GPU and queue '+idx)
    note('running '+idx)
    run([sys.executable,'-Bu','tmp/comfy/accept.py',idx]+(['poll'] if submit.exists() else []))
    item=load(history/(idx+'.history.json'))
    assert item['status']['status_str']=='success'
    key=item['prompt'][1]
    persisted=sqlite3.connect('file:workspace/comfy/private/h3-history.sqlite3?mode=ro',uri=True)
    assert persisted.execute('select count(*) from clips where id=?',(key,)).fetchone()[0]==1
    assert call('/api/jobs/'+key)['status']=='completed'
    imgs=item['outputs']['7']['images']
    path=out/imgs[0]['subfolder']
    meta=load(path/'result.json')
    assert len(imgs)==len(meta['frames'])==(3 if idx=='07' else 2)
    assert len(set(i['sha256'] for i in meta['frames']))==len(imgs)
    for info,img in zip(meta['frames'],imgs):
        f=path/info['filename']
        assert hashlib.sha256(f.read_bytes()).hexdigest()==info['sha256']
        assert call('/api/view?'+parse.urlencode({k:img[k] for k in ['subfolder','filename','type']}))==f.read_bytes()
        run(['bin/ffmpeg','-v','error','-xerror','-i',f,'-f','null','-'])
    run(['bin/ffmpeg','-v','error','-y','-start_number','1','-i',path/'frame-%02d.png','-vf','scale=448:256,tile='+str(len(imgs))+'x1:padding=6:color=white','-frames:v','1',path/'board.jpg'])
    summary=dict(folder=str(path),prompt_id=key,frames=meta['frames'],total=meta['elapsed_s'],peak_MiB=meta['peak_allocated_mib'])
    (log/(idx+'.json')).write_text(json.dumps(summary,indent=2))
    if idx=='08':
        run([sys.executable,'-B','tmp/comfy/verify_job.py',idx])
        summary['video']=load(history/'08.acceptance.json')['folder']
        with (log/'08.playback').open('w') as stream:run(['bash','tmp/comfy/play-jobs.sh','08'],stdout=stream)
        assert (log/'08.playback').read_text().count("'status': 'ended'")==2
        (log/(idx+'.json')).write_text(json.dumps(summary,indent=2))
    return summary
try:
    wait_until(lambda:load(log/'status.json')['state']=='complete','waiting for checkpoint')
    ready()
    a=submit('07')
    note('07 verified',folder=a['folder'])
    b=submit('08')
    note('success',board=a['folder'],keyframes=b['folder'],video=b['video'])
except Exception as exc:
    note('failed',error=type(exc).__name__)
    raise
