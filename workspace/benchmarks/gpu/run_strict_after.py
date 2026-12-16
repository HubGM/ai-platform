import pathlib,subprocess,time,os,json,csv,datetime,argparse
ROOT=pathlib.Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('logdir',type=pathlib.Path);options=parser.parse_args();LOG=options.logdir.resolve()
if list(LOG.glob('concurrent_strict-gpu*.jsonl')):raise SystemExit('Refusing to overwrite existing strict results; use a fresh suite log directory')
status={'phase':'waiting_for_stability','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'barrier':'all 10 ranks ready before each fp32/bf16/d2d/h2d/d2h timed stage; 1ms host polling resolution'}
def save():
 status['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();(LOG/'strict-status.json').write_text(json.dumps(status,indent=2))
save();started=time.monotonic()
while True:
 r=json.loads((LOG/'status.json').read_text())
 if r['phase']=='failed':raise RuntimeError('Stability failed, refusing post-test benchmark')
 if r['phase']=='complete':break
 if time.monotonic()-started>2100:raise RuntimeError('Wait stability timed out')
 time.sleep(2)
time.sleep(3)
r=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
if r.strip():raise RuntimeError('GPU occupied before strict benchmark '+r)
barrier_root=LOG/('phase-barriers-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));barrier_root.mkdir()
status['barrier_directory']=str(barrier_root)
status['phase']='running';status['start_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
uuids={int(row[0]):row[1].strip() for row in csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True).splitlines())}
jobs=[]
try:
 for gpu in range(10):
  env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=uuids[gpu],LD_LIBRARY_PATH='/usr/local/cuda-12.8/lib64:'+env.get('LD_LIBRARY_PATH',''),GPU_SUITE_BARRIER_DIR=str(barrier_root),GPU_SUITE_GPU=str(gpu),CUDA_CACHE_PATH=str(ROOT/'cuda-cache'))
  cmd=['numactl',f'--cpunodebind={0 if gpu<5 else 1}',str(ROOT/'gpu_suite_barrier'),'bench']
  f=(LOG/f'concurrent_strict-gpu{gpu}.jsonl').open('w');p=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
  jobs.append((gpu,p,f,cmd))
 status['jobs']=[{'gpu':g,'pid':p.pid,'command':c} for g,p,f,c in jobs];save()
 began=time.monotonic()
 while any(p.poll() is None for g,p,f,c in jobs):
  if any(p.poll() not in (None,0) for g,p,f,c in jobs):raise RuntimeError('strict subprocess failure')
  if time.monotonic()-began>120:raise RuntimeError('strict benchmark timeout')
  r=subprocess.check_output(['nvidia-smi','--query-gpu=index,temperature.gpu,power.draw,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)
  with (LOG/'strict-telemetry.csv').open('a') as f:
   for l in r.splitlines():
    f.write(str(time.time())+','+l+'\n')
    if int(l.split(',')[1])>=85:raise RuntimeError('85C threshold reached')
  time.sleep(.5)
 if any(p.returncode!=0 for g,p,f,c in jobs):raise RuntimeError('Nonzero subprocess exit at final completion')
 status['phase']='complete';status['exit_codes']={g:p.returncode for g,p,f,c in jobs};status['end_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
except BaseException as error:
 status['phase']='failed';status['error']=str(error);save();raise
finally:
 for g,p,f,c in jobs:
  if p.poll() is None:p.terminate()
 for g,p,f,c in jobs:
  try:p.wait(timeout=5)
  except subprocess.TimeoutExpired:p.kill();p.wait()
  f.close()
print(json.dumps(status),flush=True)
(LOG/'gpu-diagnostics-after.txt').write_text(subprocess.check_output(['nvidia-smi','-q','-d','ECC,ROW_REMAPPER,PAGE_RETIREMENT,PERFORMANCE,TEMPERATURE,POWER'],text=True))
(LOG/'gpu-final.csv').write_text(subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,temperature.gpu','--format=csv'],text=True))
subprocess.run(['python3',str(ROOT/'summarize.py'),str(LOG)],check=True)
