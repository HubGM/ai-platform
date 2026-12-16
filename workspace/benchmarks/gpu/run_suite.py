import pathlib,subprocess,os,json,time,datetime,signal,csv
ROOT=pathlib.Path(__file__).resolve().parent
LOG=pathlib.Path('/lfs1/users/chyan/ai-platform/logs/gpu-comprehensive')/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
LOG.mkdir(parents=True)
BIN=ROOT/'gpu_suite'
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def gpu_processes():
 r=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
 return {int(x.strip()) for x in r.stdout.splitlines() if x.strip().isdigit()}
def launch(gpu,mode,label,duration=1800):
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=UUIDS[gpu];env['LD_LIBRARY_PATH']='/usr/local/cuda-12.8/lib64:'+env.get('LD_LIBRARY_PATH','');env['CUDA_CACHE_PATH']=str(ROOT/'cuda-cache')
 f=(LOG/f'{label}-gpu{gpu}.jsonl').open('w')
 cmd=[str(BIN),mode]+([str(duration),'50'] if mode=='stress' else [])
 # GPU-local CPU affinity, no hard global/system changes.
 cmd=['numactl',f'--cpunodebind={0 if gpu<5 else 1}']+cmd
 p=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
 return {'gpu':gpu,'pid':p.pid,'command':cmd,'log':f.name,'proc':p,'stream':f}
def persist():
 status['updated_utc']=utc();(LOG/'status.json').write_text(json.dumps(status,indent=2))
def wait_group(jobs,timeout,monitor=False):
 started=time.monotonic();last=0
 while any(j['proc'].poll() is None for j in jobs):
  if any(j['proc'].poll() not in (None,0) for j in jobs):raise RuntimeError('GPU subprocess failed')
  if time.monotonic()-started>timeout:raise RuntimeError('GPU subprocess timed out')
  if time.monotonic()-last>5:
   last=time.monotonic()
   active={j['pid'] for j in jobs}
   others=gpu_processes()-active
   if others:raise RuntimeError(f'Foreign GPU processes detected: {sorted(others)}')
   r=subprocess.run(['nvidia-smi','--query-gpu=index,temperature.gpu,power.draw,utilization.gpu,memory.used,clocks.sm,clocks.mem,pcie.link.gen.current,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
   now=time.time()
   with (LOG/'telemetry.csv').open('a') as f:
    for line in r.stdout.splitlines():
     f.write(str(now)+','+line+'\n')
     fields=line.split(',')
     if int(fields[1])>=85:raise RuntimeError('GPU temperature reached 85C safety threshold')
   if monitor:
    status['elapsed_s']=time.monotonic()-started;status['exit_codes']={str(j['gpu']):j['proc'].poll() for j in jobs};persist()
  time.sleep(.5)
 if any(j['proc'].returncode!=0 for j in jobs):raise RuntimeError('Nonzero subprocess exit at final completion')
 for j in jobs:j['stream'].close()
 return [dict(gpu=j['gpu'],pid=j['pid'],exit_code=j['proc'].returncode,command=j['command'],log=j['log']) for j in jobs]
GPUINFO=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
UUIDS={int(row[0]):row[1].strip() for row in csv.reader(GPUINFO.splitlines())}
status={'created_utc':utc(),'duration_s':1800,'pattern_GiB_per_GPU':50,'phase':'initializing','log_dir':str(LOG),'gpu_mapping':UUIDS}
persist();print('LOG_DIR',LOG,flush=True)
if gpu_processes():raise RuntimeError('GPU tasks already active; refusing benchmarks')
(LOG/'telemetry.csv').write_text('epoch,gpu,temp_C,power_W,util_pct,memory_MiB,sm_MHz,mem_MHz,pcie_gen,hw_thermal,sw_thermal\n')
jobs=[]
try:
 status['phase']='sequential_benchmarks';persist();status['sequential']=[]
 for gpu in range(10):
  jobs=[launch(gpu,'bench','sequential')];status['sequential']+=wait_group(jobs,120);persist();print('SEQ_DONE',gpu,flush=True)
 status['phase']='concurrent_benchmarks';persist();jobs=[launch(g,'bench','concurrent') for g in range(10)]
 status['concurrent']=wait_group(jobs,120);persist();print('CONCURRENT_DONE',flush=True)
 # Quick stress validates new checker before committing 30-minute work.
 jobs=[launch(0,'stress','smoke',3)];status['smoke']=wait_group(jobs,120);persist();print('SMOKE_DONE',flush=True)
 status['phase']='stability';status['stress_start_utc']=utc();status['expected_end_utc']=(datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(seconds=1800)).isoformat()
 jobs=[launch(g,'stress','stability') for g in range(10)]
 status['jobs']=[{k:v for k,v in j.items() if k not in ('proc','stream')} for j in jobs];persist();print('STABILITY_START',status['stress_start_utc'],'END',status['expected_end_utc'],flush=True)
 status['stability']=wait_group(jobs,1920,True);status['exit_codes']={str(item['gpu']):item['exit_code'] for item in status['stability']};status['phase']='complete';status['stress_end_utc']=utc();persist();print('STABILITY_COMPLETE',flush=True)
except BaseException as error:
 status['phase']='failed';status['error']=str(error);persist()
 for j in jobs:
  p=j['proc']
  if p.poll() is None:p.terminate()
 for j in jobs:
  try:j['proc'].wait(timeout=10)
  except subprocess.TimeoutExpired:j['proc'].kill();j['proc'].wait()
  j['stream'].close()
 raise
finally:
 (LOG/'gpu-final.csv').write_text(subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,temperature.gpu','--format=csv'],text=True))
