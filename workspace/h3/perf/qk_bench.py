"""E6, H3 QK norm + RoPE + Ulysses packing on four GPUs. No model or service.

bin/with-h3-research envs/h3-research/bin/python -I -B -u workspace/h3/perf/qk_bench.py --gpu-group numa0
"""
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
from ulysses_probe import DEVICES, GROUPS, LOCAL, ROOT, launch

TOKENS = LOCAL[1]
LENGTHS = (1, 31, 127, TOKENS)
STAGES = ('local', 'with_nccl')
MODES = ('native', 'triton')


def send_layout(x):
    """Exactly comm.all_to_all_4D's forward permutation, dropping the unit batch."""
    t = x.shape[0]
    return x.unsqueeze(0).reshape(1,t,2,14,128).transpose(0,2).contiguous().view(2,t,14,128)


def compare(torch, stage, t, reference, candidate):
    shape = (2,t,14,128) if stage == 'local' else (1,2*t,14,128)
    for label, a, b in zip('QK', reference, candidate, strict=True):
        check(a.shape == b.shape == shape and a.dtype == b.dtype == torch.bfloat16
              and a.device == b.device and a.is_contiguous() and b.is_contiguous(),
              f'bad {label} layout {stage} T={t}')
        same = a.view(torch.int16) == b.view(torch.int16)
        if not bool(same.all()):
            raise ValueError(f'{label} {stage} T={t} differs in {(~same).sum().item()} BF16 values, '
                             f'max_abs={(a.float()-b.float()).abs().max().item()}')


def worker(folder, rank):
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    from vllm_omni.diffusion.distributed import comm
    from vllm_omni.diffusion.layers.fused_qk_norm_rope import fused_qk_norm_rope
    import qk_pack

    plan = json.loads((folder/'plan.json').read_text())
    props = torch.cuda.get_device_properties(rank)
    check(torch.cuda.device_count() == 4 and str(props.uuid).lower().removeprefix('gpu-') ==
          plan['uuids'][rank].lower().removeprefix('gpu-'), 'CUDA device mismatch')
    deadline = timedelta(seconds=90)
    dist.init_process_group('nccl', init_method=(folder/'store').as_uri(), rank=rank,
                            world_size=4, timeout=deadline, device_id=torch.device('cuda', rank))
    try:
        for members in GROUPS:
            group = dist.new_group(members, timeout=deadline)
            if rank in members:
                pg = group
        check(dist.get_process_group_ranks(pg) == GROUPS[rank % 2], 'SP group mismatch')
        gen = torch.Generator(device='cuda').manual_seed(plan['seed_base'] + rank)

        def inputs(t):
            def rand(*shape, dtype=torch.bfloat16):
                return torch.randn(shape, generator=gen, device='cuda', dtype=dtype)
            # The real projection is a packed [T, 10752] tensor with strided Q and K.
            packed = rand(t,3,28,128)
            phase = rand(t,48,dtype=torch.float32)
            table = torch.cat((phase.cos(), phase.sin()), -1).bfloat16()
            return packed[:,0], packed[:,1], rand(128), rand(128), table, 1e-5

        def exchange(x):
            out = torch.empty_like(x)
            dist.all_to_all_single(out, x, group=pg)
            return out.view(1,2*x.shape[1],14,128)

        def apply(stage, mode, args):
            if mode == 'native':
                qk = fused_qk_norm_rope(*args)
                if stage == 'local':
                    return tuple(send_layout(x) for x in qk)
                return tuple(comm.all_to_all_4D(x.unsqueeze(0),2,1,group=pg) for x in qk)
            pair = qk_pack.pack(*args)
            return pair if stage == 'local' else tuple(exchange(x) for x in pair)

        def verify(t, args):
            for stage in STAGES:
                compare(torch, stage, t, *(apply(stage,m,args) for m in MODES))

        for length in LENGTHS[:-1]:
            verify(length,inputs(length))
        args = inputs(TOKENS)
        verify(TOKENS,args)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        trials = {}
        for stage in STAGES:
            trials[stage] = {m:[] for m in MODES}
            for _ in range(plan['warmup']):
                for mode in MODES:
                    apply(stage,mode,args)
            for i in range(plan['iters']):
                for mode in MODES[::1 if i % 2 == 0 else -1]:
                    dist.barrier()
                    torch.cuda.synchronize()
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start.record()
                    outputs = apply(stage,mode,args)
                    end.record()
                    end.synchronize()
                    trials[stage][mode].append(dict(cuda_ms=start.elapsed_time(end),
                        peak_extra_mib=(torch.cuda.max_memory_allocated()-base)/MIB))
                    del outputs
        verify(TOKENS,inputs(TOKENS))
        dist.barrier()
        run.write(folder/f'rank{rank}.json', dict(rank=rank, gpu=DEVICES[rank], bitwise=True,
                  nccl=torch.cuda.nccl.version(), torch=torch.__version__, verified_lengths=LENGTHS,
                  q_stride=args[0].stride(), k_stride=args[1].stride(), trials=trials))
    finally:
        dist.destroy_process_group()


def summarize(rows, iters):
    check([r['rank'] for r in rows] == list(range(4)) and [r['gpu'] for r in rows] == DEVICES
          and all(r['bitwise'] is True and tuple(r['verified_lengths']) == LENGTHS
                  and r['q_stride'] == r['k_stride'] == [10752,128,1] for r in rows), 'rank or validation mismatch')
    results, table = {}, []
    for stage in STAGES:
        summary = results[stage] = {}
        timings = {}
        for mode in MODES:
            samples = [r['trials'][stage][mode] for r in rows]
            check(all(len(s) == iters for s in samples) and
                  all(math.isfinite(t['cuda_ms']) and t['cuda_ms'] > 0 and
                      math.isfinite(t['peak_extra_mib']) and t['peak_extra_mib'] > 0
                      for s in samples for t in s), 'missing or invalid samples')
            times = timings[mode] = [[t['cuda_ms'] for t in trial] for trial in zip(*samples, strict=True)]
            summary[mode] = dict(slowest_median_ms=median(map(max,times)),
                rank_medians_ms=list(map(median,zip(*times))), peak_extra_mib=max(
                    t['peak_extra_mib'] for s in samples for t in s))
        native, fused = (summary[m]['slowest_median_ms'] for m in MODES)
        summary.update(saved_ms=native-fused, saved_pct=100*(1-fused/native))
        for i in range(iters):
            row = dict(stage=stage,iteration=i+1,first=MODES[i%2])
            for mode in MODES:
                values = timings[mode][i]
                row.update({f'{mode}_rank{j}_ms':round(v,6) for j,v in enumerate(values)})
                row[mode+'_slowest_ms'] = round(max(values),6)
            table.append(row)
    return results, table


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-group',required=True,choices=['numa0'])
    parser.add_argument('--warmup',type=int,default=5)
    parser.add_argument('--iters',type=int,default=40)
    parser.add_argument('--timeout',type=int,default=240)
    args = parser.parse_args(argv)
    if not (1 <= args.warmup <= 50 and 2 <= args.iters <= 200 and args.iters % 2 == 0
            and 1 <= args.timeout <= 900):
        parser.error('expected warmup 1..50, even iters 2..200, timeout 1..900 seconds')
    return args


def main():
    os.umask(0o077)
    args = arguments()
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
        folder = output/('qk-'+run.stamp())
        folder.mkdir()
        print(folder,flush=True)
        with (folder/'preflight.json').open('w') as out:
            subprocess.run([sys.executable,'-I','-B',ROOT/'workspace/h3/preflight.py','--gpus',devices],
                           check=True,env=env,timeout=30,stdout=out)
        ids = dict(line.split(', ') for line in run.smi('gpu=index,uuid',devices).splitlines())
        run.write(folder/'plan.json', dict(**vars(args), order=DEVICES, sp_ranks=GROUPS, seed_base=1209,
            uuids=[ids[str(i)] for i in DEVICES], tokens=TOKENS, dtype='bfloat16',
            versions={p:importlib.metadata.version(p) for p in ('vllm-omni','torch','triton')},
            sha256={p:hashlib.sha256((HERE/p).read_bytes()).hexdigest() for p in ('qk_pack.py','qk_bench.py')}))
        fields = 'timestamp,index,memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.current.sm,pcie.link.gen.current,pcie.link.width.current'
        try:
            with (folder/'telemetry.csv').open('w') as out:
                monitor = subprocess.Popen(['nvidia-smi','-i',devices,'--query-gpu='+fields,
                                            '--format=csv,nounits','-lms','500'],stdout=out)
                try:
                    launch(folder,env,locks,args.timeout,module='qk_bench')
                    check(monitor.poll() is None,'telemetry monitor stopped early')
                finally:
                    monitor.terminate()
                    monitor.wait(timeout=15)
            rows = [json.loads((folder/f'rank{i}.json').read_text()) for i in range(4)]
            result,table = summarize(rows,args.iters)
            with (folder/'trials.csv').open('x',newline='') as stream:
                writer = csv.DictWriter(stream,fieldnames=table[0],lineterminator='\n')
                writer.writeheader()
                writer.writerows(table)
        except BaseException as exc:
            run.write(folder/'summary.json',dict(status='failed',reason=type(exc).__name__))
            raise
        run.write(folder/'summary.json',dict(status='verified',stages=result))
        print(json.dumps(result))


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
