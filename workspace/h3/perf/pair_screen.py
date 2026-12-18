"""Screen H3-size BF16 collectives on two concurrent TP or SP pairs, one process per GPU."""
import argparse
import datetime
import fcntl
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(HERE))
import run
from protocols import PROFILES

# Input elements per rank, as recorded by the 2026-12-18 H3 hot trace.
CASES = {'tp': (107003904, [[0,1],[2,3]]), 'sp': (71335936, [[0,2],[1,3]])}
TRIALS, ITERS = 5, 20


def worker(rank, folder):
    import torch
    import torch.distributed as dist
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', init_method=(folder/'store').as_uri(), rank=rank,
                            world_size=4, timeout=datetime.timedelta(seconds=90),
                            device_id=torch.device('cuda',rank))
    try:
        result = dict(rank=rank, torch=torch.__version__, nccl=torch.cuda.nccl.version())
        for case,(size,pairs) in CASES.items():
            for ranks in pairs:
                group = dist.new_group(ranks)
                if rank in ranks:
                    active, members = group, ranks
            x = torch.full((size,), rank+1, device='cuda', dtype=torch.bfloat16)
            y = torch.empty_like(x)
            def call():
                if case=='tp':
                    dist.all_reduce(x,group=active)
                else:
                    dist.all_to_all_single(y,x,group=active)
            def check(n):
                # Each further reduction doubles the exactly representable pair sum.
                if case=='tp':
                    valid = (x == (sum(members)+2)*2**(n-1)).all().item()
                else:
                    valid = all((v == peer+1).all().item() for v,peer in zip(y.chunk(2),members))
                if not valid:
                    raise RuntimeError(f'{case} validation failed for rank {rank}')
            for _ in range(10):
                call()
            check(10)
            times = []
            for _ in range(TRIALS):
                x.fill_(rank+1)
                y.fill_(0)
                dist.barrier()
                torch.cuda.synchronize()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(ITERS):
                    call()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end)/ITERS)
                check(ITERS)
            result[case] = times
            del x,y
        (folder/f'rank{rank}.json').write_text(json.dumps(result,indent=2))
    finally:
        dist.destroy_process_group()


def measure(folder, name, group):
    folder.mkdir()
    order = run.GROUPS[group]['A']
    env = {k:v for k,v in os.environ.items() if not k.startswith('NCCL_')}
    env.update(PROFILES[name])
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=order,OMP_NUM_THREADS='1',
               NCCL_DEBUG='INFO',NCCL_DEBUG_SUBSYS='INIT,TUNING,GRAPH,P2P,SHM',
               NCCL_DEBUG_FILE=str(folder/'nccl.%p.log'))
    node = group[-1]
    procs = []
    with (folder/'workers.log').open('w') as log:
        try:
            for rank in range(4):
                cmd = ['numactl', '--cpunodebind='+node, '--membind='+node, sys.executable,
                       '-I','-B',__file__,'--worker',str(rank),'--folder',str(folder)]
                procs.append(subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT))
            deadline = time.monotonic()+160
            while any(p.poll() is None for p in procs):
                if any(p.poll() not in (0,None) for p in procs) or time.monotonic()>deadline:
                    raise RuntimeError(f'failed or timed out, see {folder}/workers.log')
                time.sleep(.2)
            if any(p.returncode for p in procs):
                raise RuntimeError(f'worker failed, see {folder}/workers.log')
        finally:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
            for p in procs:
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
    rows = [json.loads((folder/f'rank{i}.json').read_text()) for i in range(4)]
    return aggregate(rows,name,order)


def aggregate(rows, name, order):
    if ([r['rank'] for r in rows] != list(range(4)) or
            any(r['nccl'] != rows[0]['nccl'] for r in rows)):
        raise ValueError('expected four distinct ranks with matching NCCL')
    summary = dict(profile=name, override=PROFILES[name],order=order, nccl=rows[0]['nccl'])
    for key in CASES:
        if any(len(r[key]) != TRIALS or any(not math.isfinite(t) or t<=0 for t in r[key]) for r in rows):
            raise ValueError('incomplete or invalid timings')
        slowest = [max(t) for t in zip(*(r[key] for r in rows),strict=True)]
        summary[key+'_ms'] = round(median(slowest),5)
        summary[key+'_trials'] = slowest
    return summary


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-group',choices=sorted(run.GROUPS))
    parser.add_argument('profiles',nargs='*',help=', '.join(PROFILES))
    parser.add_argument('--worker',type=int,choices=range(4),help=argparse.SUPPRESS)
    parser.add_argument('--folder',type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if ROOT.stat().st_dev==Path('/').stat().st_dev or ROOT!=Path.cwd():
        raise RuntimeError('run from the data disk project root')
    if args.worker is not None:
        worker(args.worker,args.folder)
        return
    if not args.gpu_group or not args.profiles or any(p not in PROFILES for p in args.profiles):
        parser.error('choose assigned --gpu-group and one or more profiles')
    locks = []
    for name in run.lock_names(args.gpu_group):
        lock = (ROOT/'locks'/(name+'.lock')).open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        locks.append(lock)
    session = ROOT/'outputs/h3/experiments'/('screen-'+run.stamp())
    session.mkdir()
    run.write(session/'plan.json',dict(cases=CASES, trials=TRIALS, iterations=ITERS,
                                       profiles=args.profiles, gpu_group=args.gpu_group))
    run.note(session)
    logdir = ROOT/'logs/h3/perf'
    logdir.mkdir(parents=True,exist_ok=True)
    (logdir/'screen-latest').write_text(session.name)
    results = []
    for i,name in enumerate(args.profiles):
        if (session/'STOP').exists():
            break
        subprocess.run([sys.executable,'-I','-B',ROOT/'workspace/h3/preflight.py',
                        '--gpus',run.GROUPS[args.gpu_group]['B']],check=True,stdout=subprocess.DEVNULL)
        row = measure(session/f'{i:02}-{name}',name,args.gpu_group)
        results.append(row)
        run.write(session/'results.json',results)
        run.note(name,'TP',row['tp_ms'],'SP',row['sp_ms'])
        time.sleep(1)


if __name__=='__main__':
    main()
