"""Resume monitoring an already-submitted last case. No generation request."""
from bench import *
folder=ROOT/'outputs/h3/experiments'/(ROOT/'logs/h3/steps/latest').read_text().strip()
manifest=read(folder/'manifest.json')
target=folder/'s1-50'
key=read(target/'submitted.json')['prompt_id']
assert not (target/'result.json').exists()
submitted=datetime.datetime.strptime('20261214T064351Z','%Y%m%dT%H%M%SZ').replace(tzinfo=datetime.timezone.utc).timestamp()
with (target/'gpu.csv').open('a') as f:
    while time.time()-submitted<1500:
        history=call('/api/history/'+key)
        if key in history:break
        ts=time.time()-submitted
        for line in query():print(f'{ts:.3f},'+line,file=f)
        f.flush()
        time.sleep(2)
item=history[key]
status=item['status']
save(target/'status.json',status)
assert status['status_str']=='success'
path=OUT/item['outputs']['4']['images'][0]['subfolder']
assert read(path/'api.json')['prompt']==read(target/'input.json')['prompt']
elapsed=(status['messages'][-1][-1]['timestamp']-status['messages'][0][-1]['timestamp'])/1000
lines=HLOG.read_text(errors='replace').split('06:43:51')[-1]
timings=re.findall(r'APIServer pid=(\d+).*?\[OmniTiming\].*?engine=([\d.]+)s',lines)
if len(timings)!=1:
    lines=HLOG.read_text(errors='replace').split('video_gen_4b74a9b12898497e90edc7b47b7ebeb4 HTTP',1)[-1]
    timings=re.findall(r'APIServer pid=(\d+).*?\[OmniTiming\] req=video_gen_4b74a9b12898497e90edc7b47b7ebeb4.*?engine=([\d.]+)s',lines)
assert '50/50 [' in lines and len(timings)==1
pid,engine=timings[0]
assert int(pid)==manifest['results'][0]['pid']
result=dict(case='s1-50',shot=1,steps=50,seed=121308,pid=int(pid),engine_s=float(engine),elapsed_s=elapsed,prompt_id=key,output=str(path.relative_to(ROOT)),sha256=sha(path/'h3.mp4'),gpu_monitor_resumed=True)
save(target/'result.json',result)
manifest['results'].append(result)
save(folder/'manifest.json',manifest)
print(result)
