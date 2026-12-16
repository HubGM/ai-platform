"""Replay actual UI requests and retain per-run timings. No cache or server changes."""
from pathlib import Path
import datetime,time,json,sys,hashlib,re,os
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'tmp/comfy'))
from check import call,logs,work
folder=root/'logs/h3/fast'
server=logs/'h3.log'
def read(f):return json.loads(f.read_text())
def save(f,x):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False))
    tmp.replace(f)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
def run(idx,label):
    out=folder/label
    out.mkdir(exist_ok=True)
    job=read(work/(idx+'-api.json'))
    st=out/'request.json'
    if (out/'result.json').exists():return
    if not st.exists():
        if any(call('/api/queue').values()):raise RuntimeError('ComfyUI busy')
        start=server.stat().st_size
        response=call('/api/prompt',job)
        assert not response.get('node_errors')
        save(st,dict(time=now(),start=start,idx=idx,prompt_id=response['prompt_id']))
    req=read(st)
    key=req['prompt_id']
    print(now(),label,key,flush=True)
    for _ in range(600):
        hist=call('/api/history/'+key)
        if key in hist:break
        time.sleep(2)
    item=hist[key]
    status=item['status']
    save(out/'status.json',status)
    if status['status_str']!='success':raise RuntimeError(str(status['messages'][-1])[:1300])
    clip=root/'outputs/h3/comfyui'/item['outputs']['4']['images'][0]['subfolder']
    assert read(clip/'api.json')['prompt']==job['prompt']
    elapsed=(status['messages'][-1][-1]['timestamp']-status['messages'][0][-1]['timestamp'])/1000
    with server.open('rb') as stream:
        stream.seek(req['start'])
        log=stream.read().decode(errors='replace')
    timings=re.findall(r'APIServer pid=(\d+).*?\[OmniTiming\].*?engine=([\d.]+)s',log)
    sampling=re.findall(r'Video sampling params: steps=(\d+) .*?seed=(\d+)',log)
    expected='4' if idx=='11' else '50'
    assert sampling==[(expected,'1209')] and len(timings)==1 and f'{expected}/{expected} [' in log,(sampling,timings)
    pid,t=timings[0]
    lines=[l for l in log.splitlines() if any(w in l for w in ('Video sampling params:','[OmniTiming]','Applied extra_params:','H3 startup','Fused FastH3','FastH3 adapter','FastH3 schedule'))]
    (out/'engine.log').write_text('\n'.join(lines)+'\n')
    res=dict(label=label,prompt_id=key,output=str(clip.relative_to(root)),pid=int(pid),engine_s=float(t),workflow_s=elapsed,steps=int(expected),started_backend='H3 startup' in log,sha256=hashlib.sha256((clip/'h3.mp4').read_bytes()).hexdigest())
    save(out/'result.json',res);print(now(),res,flush=True)
if __name__=='__main__':
    os.umask(0o077)
    for name in sys.argv[2:]:run(sys.argv[1],name)
