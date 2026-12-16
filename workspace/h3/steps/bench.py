"""Matched, warm, real ComfyUI FL2VA runs. One prompt at a time. No model changes."""
from pathlib import Path
import sys,json,subprocess,hashlib,time,datetime,os,re,fcntl,copy
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'tmp/comfy'))
from check import call,work,logs
OUT=ROOT/'outputs/h3/comfyui'
SOURCE=OUT/'shorts/20261213T120914Z-3680d096'
HLOG=logs/'h3.log'
def read(f):return json.loads(f.read_text())
def save(f,d):
    t=f.with_suffix('.partial')
    t.write_text(json.dumps(d,ensure_ascii=False,indent=2))
    t.replace(f)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
def query():
    return subprocess.check_output(['nvidia-smi','-i','5,6,8,9','--query-gpu=index,power.draw,memory.used,utilization.gpu,temperature.gpu,clocks.current.sm','--format=csv,noheader,nounits'],text=True,timeout=10).strip().splitlines()
def make(idx,n):
    data=read(SOURCE/'timeline.json')
    spec=data['shots'][idx-1]['spec']
    src=OUT/data['board']/f'frame-{idx:02}.png'
    assert sha(src)==spec['frame']
    file=work/'input'/('h3-steps-'+spec['frame'][:16]+'.png')
    if not file.exists():
        with file.open('xb') as fp:fp.write(src.read_bytes())
    assert sha(file)==spec['frame']
    d=read(work/'02-api.json')
    p=d['prompt']
    nodes={k['id']:k for k in d['extra_data']['extra_pnginfo']['workflow']['nodes']}
    p['5']['inputs']['image']=nodes[5]['widgets_values'][0]=file.name
    p['3']['inputs'].update(spec['args'])
    nodes[3]['widgets_values'][2]=spec['args']['prompt']
    p['1']['inputs'].update(spec['sampling'],num_inference_steps=n)
    nodes[1]['widgets_values'][1]=n
    nodes[1]['widgets_values'][6]=spec['sampling']['seed']
    p['2']['inputs'].update(spec['params'])
    nodes[3]['title']=f'H3 · 纸船镜头 {idx} · {n} 步'
    return d
def run(folder,name,idx,n):
    target=folder/name
    target.mkdir()
    job=make(idx,n)
    save(target/'input.json',job)
    if any(call('/api/queue').values()):raise RuntimeError('ComfyUI has other work, stopped before '+name)
    before=HLOG.stat().st_size
    start=time.monotonic()
    response=call('/api/prompt',job)
    key=response['prompt_id']
    save(target/'submitted.json',response)
    print(now(),name,key,flush=True)
    with (target/'gpu.csv').open('w') as gpu:
        print('seconds,index,power_W,mem_MiB,util_pct,temp_C,sm_MHz',file=gpu)
        while time.monotonic()-start<1800:
            hist=call('/api/history/'+key)
            if key in hist:break
            ts=time.monotonic()-start
            for line in query():print(f'{ts:.3f},'+line,file=gpu)
            gpu.flush()
            time.sleep(2)
        else:raise TimeoutError(name)
    item=hist[key]
    status=item['status']
    save(target/'status.json',status)
    if status['status_str']!='success':raise RuntimeError(str(status['messages'][-1])[:650])
    path=OUT/item['outputs']['4']['images'][0]['subfolder']
    assert read(path/'api.json')['prompt']==job['prompt']
    elapsed=(status['messages'][-1][-1]['timestamp']-status['messages'][0][-1]['timestamp'])/1000
    with HLOG.open('rb') as f:
        f.seek(before)
        lines=f.read().decode(errors='replace')
    timings=re.findall(r'APIServer pid=(\d+).*?\[OmniTiming\].*?engine=([\d.]+)s',lines)
    completed=re.findall(r'(\d+)/(\d+) \[(\d+:\d+)<00:00',lines)
    print('timings',timings,completed[-2:],flush=True)
    if len(timings)!=1 or not any(a==b==str(n) for a,b,t in completed):raise RuntimeError('check actual sampling steps and engine time')
    pid,engine=timings[0]
    result=dict(case=name,shot=idx,steps=n,seed=job['prompt']['1']['inputs']['seed'],pid=int(pid),engine_s=float(engine),elapsed_s=elapsed,prompt_id=key,output=str(path.relative_to(ROOT)),sha256=sha(path/'h3.mp4'))
    save(target/'result.json',result)
    print(now(),result,flush=True)
    return result
if __name__=='__main__':
    os.umask(0o077)
    lock=(ROOT/'locks/h3-step-benchmark.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert ROOT.stat().st_dev!=os.stat('/').st_dev and OUT.resolve().is_relative_to(ROOT)
    assert not any(call('/api/queue').values())
    assert not subprocess.check_output(['ss','-lntH','sport = :8091']).strip()
    assert all(int(row.split(',')[2])<100 for row in query())
    folder=ROOT/'outputs/h3/experiments'/('steps-'+now())
    folder.mkdir()
    print(folder,flush=True)
    (ROOT/'logs/h3/steps/latest').write_text(folder.name)
    schedule=[('warmup',2,4)]+[(f's{i}-{n}',i,n) for i,steps in [(2,[50,30,20]),(1,[20,30,50])] for n in steps]
    manifest=dict(source=str(SOURCE.relative_to(ROOT)),schedule=schedule,results=[],files={str(f.relative_to(ROOT)):sha(f) for f in (Path(__file__),ROOT/'workspace/h3/serve_fl2va_4gpu.sh',work/'02-api.json',SOURCE/'timeline.json')})
    save(folder/'manifest.json',manifest)
    for name,i,n in schedule:
        res=run(folder,name,i,n)
        manifest['results'].append(res)
        save(folder/'manifest.json',manifest)
        if len({r['pid'] for r in manifest['results']})!=1:raise RuntimeError('backend changed')
    print('DONE',flush=True)
