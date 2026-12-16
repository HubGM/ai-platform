import json,csv,statistics,pathlib,argparse,datetime
p=argparse.ArgumentParser();p.add_argument('logdir',type=pathlib.Path);a=p.parse_args();root=a.logdir
status=json.loads((root/'status.json').read_text());rows=[]
for mode in ['sequential','concurrent','concurrent_strict']:
 for gpu in range(10):
  f=root/f'{mode}-gpu{gpu}.jsonl'
  if not f.is_file():continue
  values={'d2d_wrong':None}
  for line in f.read_text().splitlines():
   try:r=json.loads(line)
   except ValueError:continue
   if r.get('kind')=='gemm':values.update(fp32_pedantic_TFLOPs=r['fp32_TFLOPs'],bf16_TensorCore_TFLOPs=r['bf16_TFLOPs'],gemm_wrong=r['wrong'])
   elif r.get('kind')=='d2d':values.update(d2d_payload_GB_s=r['copy_payload_GB_s'],d2d_read_plus_write_GB_s=r['read_plus_write_GB_s'])
   elif r.get('kind')=='d2d_check':values['d2d_wrong']=r['wrong']
   elif r.get('kind')=='pcie':values.update(h2d_GB_s=r['h2d_GB_s'],d2h_GB_s=r['d2h_GB_s'],pcie_wrong=r['wrong'])
  if values:rows.append({'mode':mode,'gpu':gpu,**values})
if rows:
 with (root/'benchmark-results.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
tele=list(csv.DictReader((root/'telemetry.csv').open()));summary={}
if status.get('stress_start_utc'):
 stress_start=datetime.datetime.fromisoformat(status['stress_start_utc']).timestamp()
 tele=[row for row in tele if float(row['epoch'])>=stress_start]
for gpu in range(10):
 v=[r for r in tele if int(r['gpu'])==gpu];active=[r for r in v if float(r['util_pct'])>=90]
 summary[gpu]={}
 for name in ['temp_C','power_W','util_pct','memory_MiB','sm_MHz','mem_MHz']:
  values=[float(r[name]) for r in active]
  if values:summary[gpu][name]={'min':min(values),'median':statistics.median(values),'max':max(values)}
 summary[gpu]['active_samples']=len(active)
 summary[gpu]['thermal_throttle_samples']=sum(r['hw_thermal'].strip()=='Active' or r['sw_thermal'].strip()=='Active' for r in v)
 f=root/f'stability-gpu{gpu}.jsonl'
 parsed=[]
 if f.exists():
  for line in f.read_text().splitlines():
   try:parsed.append(json.loads(line))
   except ValueError:pass
 last=next((r for r in reversed(parsed) if r.get('kind') in ('heartbeat','stress_complete')),None)
 summary[gpu]['stress_last_record']=last
 summary[gpu]['stress_completed']=bool(last and last['kind']=='stress_complete' and last['elapsed_s']>=1800 and last['wrong']==0)
result={'phase':status['phase'],'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'measurements':rows,'telemetry':summary,'interpretation':{'fp32':'8192x8192 SGEMM, CUBLAS_COMPUTE_32F_PEDANTIC (no TF32), 20 measured iterations following 5 warmups','bf16':'8192x8192 BF16 inputs FP32 accumulation GEMM tensor-op eligible, 50 measured iterations following 5 warmups, dense FLOPs 2N^3','memory_bandwidth':'4GiB device-to-device copy (8GiB combined buffers), 20 iterations following 5 warmups; read_plus_write counts both read and write; payload counts copied bytes once','pcie':'256MiB cudaHostAlloc pinned buffers, 20 iterations, decimal GB/s; allocated/first-touched on GPU-local CPU node','correctness':'GEMM constant exact-representable inputs expected 256 and full output finite/value checks; 50GiB allocation per GPU contains 64-bit index+seed pseudorandom pattern, full checking and reseeding roughly every20s and at completion','telemetry_scope':'stability interval only, active samples utilization>=90%; 5-second sampling is not continuous monitoring',
'scope':'Synthetic CUDA compute+memory load, not equivalent to model workload or exhaustive hardware diagnostic; no changes to clocks, power limits, driver, or BIOS'}}
result['strict_benchmark_status']=json.loads((root/'strict-status.json').read_text()) if (root/'strict-status.json').exists() else None
(root/'summary.json').write_text(json.dumps(result,indent=2))
print('phase',status['phase'],'benchmarks',len(rows),'completed stress GPUs',sum(x['stress_completed'] for x in summary.values()))
for mode in ['sequential','concurrent','concurrent_strict']:
 r=[x for x in rows if x['mode']==mode]
 if r:print(mode,'FP32',min(x['fp32_pedantic_TFLOPs'] for x in r),max(x['fp32_pedantic_TFLOPs'] for x in r),'BF16',min(x['bf16_TensorCore_TFLOPs'] for x in r),max(x['bf16_TensorCore_TFLOPs'] for x in r),'D2D',min(x['d2d_read_plus_write_GB_s'] for x in r),max(x['d2d_read_plus_write_GB_s'] for x in r))
