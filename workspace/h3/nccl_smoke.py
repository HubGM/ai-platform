"""Correctness test of the deployment environment's own NCCL runtime."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(os.environ['AI_PLATFORM_ROOT'])
parser = argparse.ArgumentParser()
parser.add_argument('--rank', type=int)
parser.add_argument('--world', type=int)
parser.add_argument('--store')
parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7,8,9')
parser.add_argument('--profile', choices=['default', 'throughput'], default='default')
args = parser.parse_args()

if args.rank is not None:
    import torch
    import torch.distributed as dist
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    dist.init_process_group('nccl', init_method=args.store, rank=args.rank,
                            world_size=args.world, device_id=torch.device('cuda', 0))
    for dtype in [torch.float32, torch.bfloat16]:
        values = torch.full((2**20,), args.rank + 1, device='cuda', dtype=dtype)
        dist.all_reduce(values)
        expected = args.world * (args.world + 1) / 2
        assert bool((values == expected).all()), 'NCCL reduction result mismatch'
        torch.cuda.synchronize()
        print('NCCL_PASS', args.rank, str(dtype), expected, flush=True)
    dist.destroy_process_group()
    raise SystemExit(0)

gpus = list(map(int, args.gpus.split(',')))
rows = csv.reader(subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used',
                                           '--format=csv,noheader,nounits'], text=True).splitlines())
mapping = {int(row[0]): (row[1].strip(), int(row[2])) for row in rows}
for gpu in gpus:
    assert mapping[gpu][1] < 100, ('Selected GPU is busy', gpu)
stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
out = ROOT / 'logs/setup' / f'nccl-{args.profile}-{stamp}'
out.mkdir()
store = 'file://' + str(ROOT / 'tmp' / ('nccl-store-' + stamp))
processes, streams = [], []
started = time.monotonic()
try:
    for rank, gpu in enumerate(gpus):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = mapping[gpu][0]
        env['NCCL_DEBUG'] = 'INFO'
        if args.profile == 'throughput':
            env['NCCL_P2P_LEVEL'] = 'LOC'
        else:
            env.pop('NCCL_P2P_LEVEL', None)
        stream = (out / f'rank{rank}.log').open('w')
        streams.append(stream)
        processes.append(subprocess.Popen([sys.executable, '-u', __file__, '--rank', str(rank),
                                           '--world', str(len(gpus)), '--store', store],
                                          env=env, stdout=stream, stderr=subprocess.STDOUT))
    while any(proc.poll() is None for proc in processes):
        if any(proc.poll() not in (None, 0) for proc in processes):
            break
        if time.monotonic() - started > 180:
            break
        time.sleep(0.2)
finally:
    for proc in processes:
        if proc.poll() is None:
            proc.terminate()
    for proc in processes:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    for stream in streams:
        stream.close()
result = {'profile': args.profile, 'gpus': gpus, 'exit_codes': [p.returncode for p in processes],
          'seconds': time.monotonic() - started,
          'status': 'PASS' if all(p.returncode == 0 for p in processes) else 'FAIL',
          'log_dir': str(out)}
(ROOT / 'logs/setup' / f'nccl-smoke-{args.profile}.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
assert result['status'] == 'PASS'
