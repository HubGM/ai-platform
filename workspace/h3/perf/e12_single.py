"""E12.2 synthetic, post-Ulysses, single-GPU cuDNN BF16 probe.

bin/with-h3-research envs/h3-research/bin/python -I -B -u workspace/h3/perf/e12_single.py --gpu 0
"""
import argparse
from contextlib import ExitStack
import csv
from functools import cache
import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import signal
from statistics import mean, median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import attention_probe as probe
import e11_tune
import run
from e9_compare import table
from report import ensure, load

VALID = (39777, 39804)
HEADS = 14
WIDTH = 128
SHAPE = (1, 39808, HEADS, WIDTH)
FIRST = (14, 3, 11, 4, 7, 1, 2, 5, 6, 8, 9, 10, 12, 13)
WARMUP = 3
ITERS = 2 * len(FIRST)


def groups(first):
    ensure(type(first) is int and first in FIRST, 'invalid head split')
    return (first,) if first == HEADS else (first, HEADS-first)


@cache
def e5_timings():
    with (probe.ROOT/'docs/h3/E5-operators.csv').open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['scope'] == 'DiT_inferred']
    ranks = []
    for rank in range(4):
        ms = {r['operator']: float(r['sum_ms']) / 200 for r in rows
              if int(r['rank']) == rank and int(r['calls']) == 200}
        ranks.append((sum(ms['all_to_all_'+k] for k in 'qkv'), ms['cudnn_sdpa'], ms['all_to_all_output']))
    return ranks


def e5_budget(first):
    """E5 per-layer estimate with linear costs and zero added overhead, ms."""
    groups(first)
    if first == HEADS:
        return 0.
    f = first / HEADS
    return mean(min(sdpa*f, inbound*(1-f)) + min(outbound*f, sdpa*(1-f))
                for inbound, sdpa, outbound in e5_timings())


def summarize(cases):
    ensure([c['valid'] for c in cases] == list(VALID), 'missing K/V length')
    rows, raw = [], []
    for case in cases:
        valid = case['valid']
        ensure(len(case['trials']) == ITERS, 'incomplete timings')
        times = {h: [] for h in FIRST}
        for i, trial in enumerate(case['trials']):
            order = probe.trial_order(FIRST, i)
            ensure([r['first'] for r in trial] == list(order), 'wrong trial schedule')
            for pos, r in enumerate(trial, 1):
                h, ms = r['first'], r['cuda_ms']
                ensure(math.isfinite(ms) and ms > 0, 'invalid CUDA time')
                times[h].append(ms)
                raw.append(dict(valid=valid, iteration=i+1, position=pos, first=h, cuda_ms=ms))
        for h in FIRST:
            probe.verify_backend('CUDNN_ATTN', case['kernels'][str(h)], SHAPE[1]-valid)
            diffs = [case[key][str(h)] for key in ('before', 'after')]
            ensure(all(len(d) == HEADS and all(type(v) is int and 0 <= v <= SHAPE[1]*WIDTH
                       for v in d) for d in diffs), 'missing per-head comparison')
            different = max(sum(d) for d in diffs)
            ensure(h != HEADS or different == 0, 'non-repeatable native reference')
            delta = median(a-b for a, b in zip(times[h], times[HEADS], strict=True))
            budget = e5_budget(h)
            rows.append(dict(valid=valid, first=h, second=HEADS-h, exact=different == 0,
                             max_differing=different, median_ms=round(median(times[h]), 6),
                             paired_extra_ms=round(delta, 6), e5_ideal_ms=round(budget, 6),
                             e5_margin_ms=round(budget-delta, 6)))
    return rows, raw


def evaluate(torch, inputs, ops, meta, valid):
    # Prepare compact receives outside timing, as if each group arrived in
    # its own All-to-All receive buffer. K/V prefix slicing is in the backend.
    prepared = {}
    for h in FIRST:
        offset, parts = 0, []
        for n in groups(h):
            parts.append((ops[n], tuple(x[:, :, offset:offset+n].contiguous() for x in inputs)))
            offset += n
        prepared[h] = parts

    def call(h):
        return tuple(op.forward_cuda(*xs, meta) for op, xs in prepared[h])

    ref, = call(HEADS)
    ensure(tuple(ref.shape) == SHAPE and ref.dtype == torch.bfloat16
           and torch.isfinite(ref).all().item(), 'invalid native result')

    def verify():
        diffs = {}
        for h in FIRST:
            out = torch.cat(call(h), dim=2)
            ensure(out.shape == ref.shape and out.dtype == ref.dtype and torch.isfinite(out).all().item(),
                   'bad output')
            differing = out.view(torch.int16) != ref.view(torch.int16)
            diffs[str(h)] = differing.sum(dim=(0, 1, 3)).tolist()
        return diffs

    case = dict(valid=valid, before=verify(), trials=[], kernels={})
    for i in range(WARMUP):
        for h in probe.trial_order(FIRST, i):
            call(h)
    torch.cuda.synchronize()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(ITERS):
        trial = []
        for h in probe.trial_order(FIRST, i):
            stats = probe.timed(torch, lambda: call(h), events)
            trial.append(dict(first=h, **stats))
        case['trials'].append(trial)
    case['after'] = verify()
    # Prove dispatch for every width separately, outside all timed samples.
    for h in FIRST:
        op, xs = prepared[h][0]
        names = probe.profile(torch, lambda: op.forward_cuda(*xs, meta))
        probe.verify_backend('CUDNN_ATTN', names, SHAPE[1]-valid)
        case['kernels'][str(h)] = names
    return case


def worker(folder):
    import torch
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.backends.cudnn_attn import CuDNNAttentionBackend

    plan = load(folder/'plan.json')
    ensure(torch.cuda.device_count() == 1 and os.environ['CUDA_VISIBLE_DEVICES'] == '0', 'GPU mapping')
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    ensure(str(props.uuid).lower().removeprefix('gpu-') == plan['uuid'].lower().removeprefix('gpu-'),
           'expected physical GPU 0')
    info = dict(device=props.name, torch=torch.__version__, cudnn=torch.backends.cudnn.version(),
                omni=importlib.metadata.version('vllm-omni'), cases=[])
    impl = CuDNNAttentionBackend.get_impl_cls()
    ops = {h: impl(num_heads=h, num_kv_heads=h, head_size=WIDTH, softmax_scale=WIDTH**-0.5,
                   causal=False, backend_explicit=True) for h in FIRST}
    with torch.inference_mode():
        gen = torch.Generator(device='cuda').manual_seed(plan['seed'])
        inputs = [torch.randn(SHAPE, dtype=torch.bfloat16, device='cuda', generator=gen) for _ in range(3)]
        for valid in VALID:
            meta = AttentionMetadata(extra={'valid_kv_length': valid})
            info['cases'].append(evaluate(torch, inputs, ops, meta, valid))
            run.write(folder/'result.json', info)
            print('checked valid K/V', valid, flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True, choices=(0,))
    args = parser.parse_args()
    with ExitStack() as stack:
        locks = e11_tune.locked(stack)
        env = probe.environment(os.environ, args.gpu)
        env['FLASHINFER_WORKSPACE_BASE'] = os.environ['FLASHINFER_WORKSPACE_BASE']
        folder = e11_tune.OUTPUT / ('e12-single-'+run.stamp())
        folder.mkdir()
        print(folder, flush=True)
        with (folder/'preflight.json').open('w') as log:
            subprocess.run([sys.executable, '-I', '-B', probe.ROOT/'workspace/h3/preflight.py', '--gpus', '0'],
                           stdout=log, env=env, timeout=30, check=True)
        source = Path(__file__).read_bytes()
        (folder/'e12_single.py').write_bytes(source)
        run.write(folder/'plan.json', dict(sha256=hashlib.sha256(source).hexdigest(),
                  uuid=run.smi('gpu=uuid', '0').strip(), shape=SHAPE, valid=VALID, seed=1209, first=FIRST,
                  warmup=WARMUP, iters=ITERS, inputs='synthetic BF16 post-Ulysses QKV'))
        cmd = ['numactl', '--cpunodebind=0', '--membind=0', sys.executable, '-I', '-B', '-u', '-c',
               'import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);'
               'import e12_single;e12_single.worker(Path(sys.argv[2]))', str(HERE), str(folder)]
        with (folder/'workers.log').open('w') as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=360,
                           pass_fds=locks, check=True)
        rows, raw = summarize(load(folder/'result.json')['cases'])
        (folder/'trials.csv').write_text(table(raw))
        (folder/'summary.csv').write_text(table(rows))
        print(table(rows))


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
