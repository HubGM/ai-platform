"""E7/E8. Four GPUs, two independent TP pairs, real H3 layer, synthetic activations."""
import argparse
from contextlib import ExitStack
import csv
from datetime import timedelta
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run
from attention_probe import check, isolated_environment, MIB
from ulysses_probe import DEVICES, ROOT, launch
from tp_pipeline import MODES, SIZES, pipeline

GROUPS = [[0, 1], [2, 3]]  # TP ranks, physical 0/3 and 1/4
VARIANTS = {'native': ('native', 1), **{f'{m}{n}': (m,n) for n in SIZES for m in MODES}}
CHECKS = ('a', 'skip', 'b', 'final')


def order(i):
    names = list(VARIANTS)
    j = (i//2) % len(names)
    return (names[j:]+names[:j])[::-1 if i%2 else 1]


def error(torch, x, y):
    check(x.shape == y.shape == (19904,5376) and x.dtype == y.dtype == torch.bfloat16
          and bool(torch.isfinite(y).all()), 'invalid layer output')
    mismatches = int((x.view(torch.int16) != y.view(torch.int16)).sum())
    if not mismatches:
        return dict(bits_differ=0, max_abs=0., rel_l2=0.)
    d = x.float()-y.float()
    return dict(bits_differ=mismatches, max_abs=float(d.abs().max()),
                rel_l2=float(d.norm()/x.float().norm().clamp(min=1e-12)))


def diagnose(torch, dist, pg, rank):
    """Locate local arithmetic differences, then compare synchronous vs async directly."""
    import tp_diagnose
    import tp_layer
    records = []
    for layer in (0,24,49):
        data = tp_layer.build(torch.device('cuda',rank),rank%2,rank//2,layer=layer)
        local = data.a
        data.a = local.clone()
        dist.all_reduce(data.a,group=pg)
        for row in tp_diagnose.locate(torch,data):
            records.append(dict(layer=layer,rank=rank,**row))
        for n in SIZES:
            for serial,async_mode in [('serial_b','single'),('serial','dual')]:
                def evaluate(mode):
                    a = local.clone()
                    skip,b = pipeline(a,data.residual,data.indices,data.compute,pg,mode,n)
                    return a,skip,b,data.finish(skip,b)
                ref = evaluate(serial)
                test = evaluate(async_mode)
                different = sum(int((x.view(torch.int16)!=y.view(torch.int16)).sum())
                                for x,y in zip(ref,test,strict=True))
                check(different == 0, f'{serial} vs {async_mode} mismatch {layer=} {n=}')
                records.append(dict(layer=layer,rank=rank,chunks=n,stage=async_mode+'_vs_serial',
                                    elements=sum(x.numel() for x in ref),bits_differ=different,
                                    max_abs=0.,first_difference=False))
                del ref,test
        del data,local
    return records


def experiment(torch, dist, folder, plan, pg, rank):
    import tp_layer
    import tp_profile
    data = tp_layer.build(torch.device('cuda', rank), rank%2, rank//2, layer=plan['layer'])
    def apply(name, a):
        return pipeline(a, data.residual, data.indices, data.compute, pg, *VARIANTS[name])

    def outputs(name):
        a = data.a.clone()
        skip, b = apply(name,a)
        return (a,skip,b,data.finish(skip,b))

    def verify():
        base = outputs('native')
        checks = []
        for name in VARIANTS:
            actual = outputs(name)
            for stage, x, y in zip(CHECKS,base,actual,strict=True):
                checks.append(dict(rank=rank,name=name,stage=stage,**error(torch,x,y)))
            del actual
        return checks

    if rank == 0:
        print('loaded layer',plan['layer'],flush=True)
    before = verify()
    run.write(folder/f'initial{rank}.json',before)
    for i in range(plan['warmup']):
        for name in order(i):
            apply(name,data.a.clone())
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    trials = []
    for i in range(plan['iters']):
        for name in order(i):
            a = data.a.clone()  # restore the projection before the timed region
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start.record()
            result = apply(name,a)
            end.record()
            end.synchronize()
            trials.append(dict(name=name,iteration=i+1,cuda_ms=start.elapsed_time(end),
                               peak_extra_mib=(torch.cuda.max_memory_allocated()-baseline)/MIB))
            del result, a
        if not rank and i%5 == 0:
            print('finished iteration',i+1,flush=True)
    run.write(folder/f'timed{rank}.json',trials)
    after = verify()
    check(before == after, 'non-repeatable output')
    # No profiling in timed trials. Rendezvous after profiler setup on the CPU.
    store = dist.FileStore(str(folder/'trace-store'), 4)
    store.set_timeout(timedelta(seconds=90))
    profiles = []
    for name in VARIANTS:
        a = data.a.clone()
        torch.cuda.synchronize()
        def ready():
            store.set(f'{name}/{rank}','1')
            store.wait([f'{name}/{i}' for i in range(4)])
        p = tp_profile.profile(torch, folder, rank, name, lambda: apply(name,a), ready=ready)
        profiles.append(p)
    dist.barrier()
    run.write(folder/f'rank{rank}.json',dict(rank=rank,gpu=DEVICES[rank],meta=data.meta,
              nccl=torch.cuda.nccl.version(),trials=trials,checks=after,profiles=profiles))


def worker(folder,rank):
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    plan = json.loads((folder/'plan.json').read_text())
    props = torch.cuda.get_device_properties(rank)
    check(torch.cuda.device_count() == 4 and str(props.uuid).lower().removeprefix('gpu-') ==
          plan['uuids'][rank].lower().removeprefix('gpu-'), 'CUDA device mismatch')
    deadline = timedelta(seconds=120)
    dist.init_process_group('nccl', init_method=(folder/'store').as_uri(), rank=rank,
                            world_size=4, timeout=deadline, device_id=torch.device('cuda', rank))
    try:
        for members in GROUPS:
            group = dist.new_group(members, timeout=deadline)
            if rank in members:
                pg = group
        check(dist.get_process_group_ranks(pg) == GROUPS[rank//2], 'TP group mismatch')
        with torch.no_grad():
            if plan.get('tune'):
                import e11_bench
                run.write(folder/f'rank{rank}.json', e11_bench.benchmark(torch,dist,pg,rank,plan))
            elif plan.get('e9_tokens'):
                import e9_precision
                run.write(folder/f'rank{rank}.json', e9_precision.diagnose(torch,pg,rank,plan['e9_tokens']))
            elif plan['locate']:
                run.write(folder/f'rank{rank}.json', diagnose(torch,dist,pg,rank))
            else:
                experiment(torch,dist,folder,plan,pg,rank)
    finally:
        dist.destroy_process_group()


def summarize(rows, iters):
    check([r['rank'] for r in rows] == list(range(4)) and [r['gpu'] for r in rows] == DEVICES,
          'missing or reordered workers')
    expected = [(i+1,name) for i in range(iters) for name in order(i)]
    for rank,r in enumerate(rows):
        check([(x['iteration'],x['name']) for x in r['trials']] == expected and
              all(all(math.isfinite(x[k]) and x[k]>0 for k in ('cuda_ms','peak_extra_mib'))
                  for x in r['trials']), 'invalid trials')
        check([(x['rank'],x['name'],x['stage']) for x in r['checks']] ==
              [(rank,n,s) for n in VARIANTS for s in CHECKS], 'missing correctness test')
        check([(x['rank'],x['name']) for x in r['profiles']] ==
              [(rank,n) for n in VARIANTS], 'missing trace')
    trials = []
    for j,(i,name) in enumerate(expected):
        times = [round(r['trials'][j]['cuda_ms'],6) for r in rows]
        peak = max(r['trials'][j]['peak_extra_mib'] for r in rows)
        trials.append(dict(iteration=i,name=name,**{f'rank{k}_ms':t for k,t in enumerate(times)},
                           slowest_ms=max(times),peak_extra_mib=peak))
    checks = [c for r in rows for c in r['checks']]
    profiles = [p for r in rows for p in r['profiles']]
    times = {n:[t['slowest_ms'] for t in trials if t['name']==n] for n in VARIANTS}
    summary = []
    for name,(mode,n) in VARIANTS.items():
        current = times[name]
        neutral = {'single':'serial_b','dual':'serial'}.get(mode)
        serial = times[f'{neutral}{n}'] if neutral else current
        ps = [p for p in profiles if p['name']==name]
        exact = all(not c['bits_differ'] for c in checks if c['name']==name)
        baseline = times['native']
        savings = [a-b for a,b in zip(baseline,current)]
        observed = min(p['gemm_shared_ms'] for p in ps)
        useful = bool(neutral and exact and median(savings)>=9 and observed>0)
        summary.append(dict(name=name,median_ms=round(median(current),6),
            net_ms=round(median(baseline)-median(current),6), paired_saved_ms=round(median(savings),6),
            wins=sum(s>0 for s in savings), vs_chunked_ms=round(median(serial)-median(current),6),
            peak_extra_mib=max(t['peak_extra_mib'] for t in trials if t['name']==name),
            min_gemm_nccl_ms=observed,bitwise=exact,candidate=useful))
    return dict(summary=summary,trials=trials,checks=checks,profiles=profiles)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-group',required=True,choices=['numa0'])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--layer',type=int,choices=range(50),default=0)
    mode.add_argument('--locate',action='store_true',help='diagnose arithmetic on layers 0,24,49 without timings')
    mode.add_argument('--e9-tokens',type=int,nargs='+',help='check E9 activation prefixes on layers 0,24,49')
    parser.add_argument('--warmup',type=int,default=3)
    parser.add_argument('--iters',type=int,default=26)
    parser.add_argument('--timeout',type=int,default=300)
    args = parser.parse_args()
    if not (1 <= args.warmup <= 15 and 2 <= args.iters <= 104 and args.iters % 2 == 0
            and 1 <= args.timeout <= 900):
        parser.error('expected warmup 1..15, even iters 2..104, timeout 1..900 seconds')
    return args


def main():
    os.umask(0o077)
    args = arguments()
    if args.e9_tokens:
        import e9_precision
        e9_precision.validate(args.e9_tokens)
    output = ROOT/'outputs/h3/experiments'
    check(Path.cwd() == ROOT and ROOT.stat().st_dev != Path('/').stat().st_dev and
          output.resolve() == output and output.stat().st_dev == ROOT.stat().st_dev, 'check data disk')
    check(os.environ.get('AI_PLATFORM_ROOT') == str(ROOT) and os.environ.get('H3_RESEARCH') == '1' and
          Path(sys.prefix).resolve() == ROOT/'envs/h3-research', 'use bin/with-h3-research envs/h3-research/bin/python')
    with ExitStack() as stack:
        locks = []
        for name in run.lock_names('numa0'):
            lock = stack.enter_context((ROOT/'locks'/(name+'.lock')).open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(lock.fileno())
        env = isolated_environment(os.environ,DEVICES[0])
        env.update(CUDA_VISIBLE_DEVICES=','.join(map(str,DEVICES)),OMP_NUM_THREADS='1',
                   FLASHINFER_WORKSPACE_BASE=os.environ['FLASHINFER_WORKSPACE_BASE'])
        devices = run.GROUPS[args.gpu_group]['B']
        prefix = 'e9-check-' if args.e9_tokens else 'tp-locate-' if args.locate else 'tp-'
        folder = output/(prefix+run.stamp())
        folder.mkdir()
        print(folder,flush=True)
        with (folder/'preflight.json').open('w') as out:
            subprocess.run([sys.executable,'-I','-B',ROOT/'workspace/h3/preflight.py','--require-model','--gpus',devices],
                           check=True,env=env,timeout=30,stdout=out)
        ids = dict(line.split(', ') for line in run.smi('gpu=index,uuid',devices).splitlines())
        scripts = folder/'scripts'
        scripts.mkdir()
        sources = {}
        files = ['tp_pipeline.py','tp_bench.py','tp_profile.py','tp_layer.py','tp_diagnose.py']
        if args.e9_tokens:
            files.extend(['e9_pipeline.py','e9_precision.py'])
        for name in files:
            src = (HERE/name).read_bytes()
            (scripts/name).write_bytes(src)
            sources[name] = hashlib.sha256(src).hexdigest()
        run.write(folder/'plan.json', dict(**vars(args), order=DEVICES, tp_ranks=GROUPS, layer_tokens=19904,
            uuids=[ids[str(i)] for i in DEVICES], dtype='bfloat16',
            versions={p:importlib.metadata.version(p) for p in ('vllm-omni','torch','triton')},
            sha256=sources))
        fields = 'timestamp,index,memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.current.sm,pcie.link.gen.current,pcie.link.width.current'
        try:
            with (folder/'telemetry.csv').open('w') as out:
                monitor = subprocess.Popen(['nvidia-smi','-i',devices,'--query-gpu='+fields,
                                            '--format=csv,nounits','-lms','500'],stdout=out)
                try:
                    launch(folder,env,locks,args.timeout,module='tp_bench')
                    check(monitor.poll() is None,'telemetry monitor stopped early')
                finally:
                    monitor.terminate()
                    monitor.wait(timeout=15)
            rows = [json.loads((folder/f'rank{i}.json').read_text()) for i in range(4)]
            check(all((HERE/k).read_bytes()==(scripts/k).read_bytes() for k in sources),'worker source changed')
            if args.e9_tokens:
                tables = {'precision':e9_precision.checked_table([x for rank in rows for x in rank],args.e9_tokens)}
            elif args.locate:
                tables = {'diagnosis':[x for rank in rows for x in rank]}
            else:
                tables = summarize(rows,args.iters)
            for name,table in tables.items():
                with (folder/(name+'.csv')).open('x',newline='') as stream:
                    writer = csv.DictWriter(stream,fieldnames=table[0],lineterminator='\n')
                    writer.writeheader()
                    writer.writerows(table)
        except BaseException as exc:
            run.write(folder/'summary.json',dict(status='failed',reason=type(exc).__name__))
            raise
        if args.e9_tokens:
            run.write(folder/'summary.json',dict(status='checked',rows=len(tables['precision'])))
            print('checked',len(tables['precision']),'E9 layer/rank/shape combinations')
        elif args.locate:
            run.write(folder/'summary.json',dict(status='diagnosed',rows=len(tables['diagnosis'])))
            print('located',[(r['layer'],r['chunks'],r['stage']) for r in tables['diagnosis']
                             if r['first_difference'] and r['rank']==0])
        else:
            run.write(folder/'summary.json',dict(status='measured',variants=tables['summary']))
            print((folder/'summary.csv').read_text())


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
