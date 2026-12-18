"""H3 DiT synthetic Ulysses QKV exchange + reverse O, no attention or weights.

bin/with-platform-env envs/h3/bin/python -I -B -u workspace/h3/perf/ulysses_probe.py --gpu-group numa0
"""
import argparse
from contextlib import ExitStack
import csv
from datetime import timedelta
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import run
from attention_probe import check, environment, MIB

DEVICES = [0, 3, 1, 4]
GROUPS = [[0, 2], [1, 3]]  # physical 0/1 and 3/4
LOCAL, GLOBAL = (1, 19904, 28, 128), (1, 39808, 14, 128)
MODES = ('nccl', 'ce')


def exchange(mode, inputs, pg, comm, ce):
    # Identity in place of attention. Reversing Q must restore the local Q.
    if mode == 'nccl':
        qkv = tuple(comm.all_to_all_4D(x, 2, 1, group=pg) for x in inputs)
        return (*qkv, comm.all_to_all_4D(qkv[0], 1, 2, group=pg))
    check(mode == 'ce', 'unknown transport')
    qkv = ce.ulysses_qkv_fwd_group(*inputs, pg.group_name, 2)
    return (*qkv, ce.ulysses_o_rev(qkv[0], pg.group_name, 2))


def verify(torch, inputs, a, b):
    for x, y, shape in zip(a, b, (GLOBAL, GLOBAL, GLOBAL, LOCAL), strict=True):
        check(tuple(x.shape) == tuple(y.shape) == shape and x.dtype == y.dtype == torch.bfloat16
              and torch.equal(x, y), 'QKV or reverse output mismatch')
    check(torch.equal(a[-1], inputs[0]), 'round trip did not restore Q')


def worker(folder, rank):
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    from vllm_omni.diffusion.distributed import comm, a2a_permute as ce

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
        check(torch.cuda.can_device_access_peer(rank, rank ^ 2), 'missing SP peer access')
        gen = torch.Generator(device='cuda').manual_seed(1209 + rank)
        # H3 _project_qkv: Q/K are out-of-place norm/RoPE results, V is a
        # row-strided view of the packed linear output (one token per row).
        packed = torch.empty((LOCAL[1], 3, *LOCAL[2:]), device='cuda', dtype=torch.bfloat16)
        inputs = (torch.empty(LOCAL, device='cuda', dtype=torch.bfloat16),
                  torch.empty(LOCAL, device='cuda', dtype=torch.bfloat16), packed[:, 2].unsqueeze(0))
        def refresh():
            for x in inputs:
                x.normal_(generator=gen)
        def call(name):
            return exchange(name, inputs, pg, comm, ce)
        def validate():
            refresh()
            verify(torch, inputs, call('nccl'), call('ce'))
        results = {k: [] for k in MODES}
        refresh()
        for name in MODES:
            for _ in range(plan['warmup']):
                call(name)
        validate()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for i in range(plan['iters']):
            for mode in MODES[::1 if i % 2 == 0 else -1]:
                dist.barrier()
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start.record()
                outputs = call(mode)
                end.record()
                end.synchronize()
                results[mode].append(dict(cuda_ms=start.elapsed_time(end),
                    peak_extra_mib=(torch.cuda.max_memory_allocated()-base)/MIB))
                del outputs
        validate()
        dist.barrier()
        # Symmetric allocation is outside PyTorch's usual caching allocator.
        workspace = ce._SYMM_WORKSPACES[(inputs[0].device, pg.group_name)]
        run.write(folder/f'rank{rank}.json', dict(rank=rank, gpu=DEVICES[rank],
                  nccl=torch.cuda.nccl.version(), torch=torch.__version__, verified=True,
                  input_strides=[x.stride() for x in inputs], trials=results,
                  ce_workspace_mib=workspace.capacity_bytes/MIB))
        ce.clear_a2a_permute_workspaces()
    finally:
        dist.destroy_process_group()


def summarize(rows, iters):
    check([r['rank'] for r in rows] == list(range(4)) and
          [r['gpu'] for r in rows] == DEVICES and all(r['verified'] for r in rows),
          'invalid or incomplete ranks')
    result = {}
    for name in MODES:
        samples = [r['trials'][name] for r in rows]
        check(all(len(s) == iters for s in samples), 'missing timing')
        check(all(math.isfinite(t['cuda_ms']) and t['cuda_ms'] > 0 and
                  math.isfinite(t['peak_extra_mib']) and t['peak_extra_mib'] >= 0
                  for s in samples for t in s), 'invalid timing or memory')
        worst = [max(t['cuda_ms'] for t in trial) for trial in zip(*samples, strict=True)]
        result[name] = dict(slowest_ms=worst, median_ms=median(worst),
                            peak_extra_mib=max(t['peak_extra_mib'] for s in samples for t in s),
                            workspace_mib=max(r['ce_workspace_mib'] for r in rows) if name=='ce' else 0)
    return result


def export_trials(folder, result):
    with (folder/'trials.csv').open('w',newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('iteration','first','nccl_slowest_ms','ce_slowest_ms'))
        for i,times in enumerate(zip(*(result[k]['slowest_ms'] for k in MODES),strict=True)):
            writer.writerow((i+1,MODES[i%2],*(round(t,6) for t in times)))


def launch(folder, env, locks, timeout, module='ulysses_probe'):
    check(module in ('ulysses_probe', 'qk_bench', 'tp_bench', 'e12_bench'), 'unexpected benchmark worker')
    processes = []
    with (folder/'workers.log').open('w') as log:
        try:
            for rank in range(4):
                cmd = ['numactl', '--cpunodebind=0', '--membind=0', sys.executable, '-I','-B','-u','-c',
                       'import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);'
                       'import importlib;p=importlib.import_module(sys.argv[4]);p.worker(Path(sys.argv[2]),int(sys.argv[3]))',
                       str(HERE), str(folder), str(rank), module]
                processes.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                  start_new_session=True, pass_fds=locks))
            deadline = time.monotonic() + timeout
            while True:
                codes = [p.poll() for p in processes]
                if any(c not in (None, 0) for c in codes):
                    raise RuntimeError(f'worker failed {codes}, see {folder}/workers.log')
                if None not in codes:
                    return
                if time.monotonic() >= deadline:
                    raise TimeoutError('worker deadline exceeded')
                time.sleep(.2)
        finally:
            for p in processes:
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGTERM)
            for p in processes:
                try:
                    p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-group', required=True, choices=['numa0'])
    parser.add_argument('--warmup', type=int, default=4)
    parser.add_argument('--iters', type=int, default=20)
    parser.add_argument('--timeout', type=int, default=240)
    args = parser.parse_args()
    if not (1 <= args.warmup <= 50 and 2 <= args.iters <= 200 and args.iters % 2 == 0
            and 1 <= args.timeout <= 900):
        parser.error('expected warmup 1..50, even iters 2..200, timeout 1..900 seconds')
    output = ROOT/'outputs/h3/experiments'
    check(Path.cwd() == ROOT and ROOT.stat().st_dev != Path('/').stat().st_dev and
          output.resolve() == output and output.stat().st_dev == ROOT.stat().st_dev, 'check data disk')
    check(os.environ.get('AI_PLATFORM_ROOT') == str(ROOT) and Path(sys.prefix).resolve() == ROOT/'envs/h3',
          'use bin/with-platform-env envs/h3/bin/python')
    with ExitStack() as stack:
        locks = []
        for name in run.lock_names('numa0'):
            lock = stack.enter_context((ROOT/'locks'/(name+'.lock')).open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(lock.fileno())
        env = environment(os.environ, 0)
        env.update(CUDA_VISIBLE_DEVICES='0,3,1,4', OMP_NUM_THREADS='1')
        subprocess.run([sys.executable, '-I', '-B', ROOT/'workspace/h3/preflight.py', '--gpus','0,1,3,4'],
                       check=True, env=env, timeout=30, stdout=subprocess.DEVNULL)
        ids = dict(line.split(', ') for line in run.smi('gpu=index,uuid','0,1,3,4').splitlines())
        folder = output/('ulysses-'+run.stamp())
        folder.mkdir()
        print(folder, flush=True)
        run.write(folder/'plan.json', dict(**vars(args), order=DEVICES, sp_ranks=GROUPS,
                  uuids=[ids[str(i)] for i in DEVICES], shape=LOCAL, after=GLOBAL, dtype='bfloat16',
                  omni=importlib.metadata.version('vllm-omni'), seed_base=1209,
                  note='Synthetic QKV + reverse Q as O, no attention. Per-call allocator peaks exclude persistent CE workspace.'))
        try:
            launch(folder, env, locks, args.timeout)
            rows = [json.loads((folder/f'rank{i}.json').read_text()) for i in range(4)]
            result = summarize(rows, args.iters)
            export_trials(folder,result)
        except BaseException as exc:
            run.write(folder/'summary.json', dict(status='failed', reason=type(exc).__name__))
            raise
        run.write(folder/'summary.json', dict(status='verified', modes=result))
        for mode, metrics in result.items():
            print(mode, {k: v for k,v in metrics.items() if k != 'slowest_ms'})


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
