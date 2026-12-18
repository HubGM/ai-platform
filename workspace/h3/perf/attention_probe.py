"""One-GPU synthetic H3 DiT attention probe, independent of the inference service.

Run from the project root via bin/with-platform-env envs/h3/bin/python -I -B -u
workspace/h3/perf/attention_probe.py --gpu 0. No weights or real Q/K/V needed.
"""
import argparse
from contextlib import ExitStack
import csv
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
# FL2VA config: 56 heads, TP2 x Ulysses2. 71,335,936 elements per rank
# at each large All-to-All observed in trace-20261218T065123Z.
HEADS, DIM = 56 // 2 // 2, 128
ROWS = 71_335_936 // (HEADS * DIM)
SHAPE = (1, ROWS, HEADS, DIM)
BACKENDS = ('CUDNN_ATTN', 'FLASHINFER_ATTN')
PREFIX = 'FLASHINFER_PREFIX'
MIB = 1024**2


def arguments(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--gpu', type=int, required=True, choices=[0], help='physical GPU 0 only')
    cli.add_argument('--padding', type=int, nargs='+', default=[31,4], help='simulated suffix lengths in [1, 63]')
    cli.add_argument('--warmup', type=int, default=3)
    cli.add_argument('--iters', type=int, default=10)
    cli.add_argument('--timeout', type=int, default=240, help='worker deadline in seconds')
    args = cli.parse_args(argv)
    if (len(set(args.padding))!=len(args.padding) or any(not 1 <= p <= 63 for p in args.padding)
            or not 1 <= args.warmup <= 100 or not 2 <= args.iters <= 200):
        cli.error('expected distinct 1..63 padding rows, 1..100 warmups, 2..200 iterations')
    if not 1 <= args.timeout <= 900:
        cli.error('worker timeout must be 1..900 seconds')
    return args


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def environment(parent, gpu):
    check(gpu == 0, 'this probe is restricted to GPU 0')
    return isolated_environment(parent,gpu)


def isolated_environment(parent, gpu):
    """Prepare a single-device probe subprocess after the experiment selects its card."""
    check(type(gpu) is int and gpu >= 0, 'expected one physical GPU index')
    env = {k:v for k,v in parent.items() if not k.startswith(('NCCL_', 'NSYS_', 'KINETO_', 'CUPTI_',
           'VLLM_TORCH_PROFILER', 'CUDA_INJECTION')) and k not in ('CUDA_LAUNCH_BLOCKING', 'VLLM_API_KEY')}
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
               OMP_NUM_THREADS='2', MAX_JOBS='2', OPENBLAS_NUM_THREADS='1',
               VLLM_NO_USAGE_STATS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               FLASHINFER_NO_DOWNLOAD='1', FLASHINFER_WORKSPACE_BASE=str(ROOT/'cache/flashinfer-probe'))
    return env


def linker_path(cache, cuda):
    # pip's CUDA runtime may ship only the versioned SONAME. Supply -lcudart
    # inside this JIT workspace, without changing the venv or runtime loader.
    lib = cuda/'lib'
    if (lib/'libcudart.so').is_file():
        return str(lib)
    runtime = lib/'libcudart.so.13'
    check(runtime.is_file(), 'expected CUDA 13 runtime in the H3 environment')
    local = cache/'link'
    local.mkdir(exist_ok=True)
    check(local.resolve()==local and local.stat().st_dev==cache.stat().st_dev, 'unexpected linker directory')
    alias = local/'libcudart.so'
    if not alias.is_symlink():
        alias.symlink_to(runtime)
    check(alias.resolve()==runtime.resolve(), 'unexpected libcudart link')
    return str(local)


def verify_backend(name, kernels, padding):
    # CUPTI kernel symbols only. Neither a Python op nor a selector log proves dispatch.
    lowered = [k.lower() for k in kernels]
    cudnn = any('cudnn' in k and 'sdpa' in k for k in lowered)
    prefill = [k for k in lowered if 'batchprefillwithraggedkvcachekernel' in k]
    flashinfer = bool(prefill)
    check(name in (*BACKENDS,PREFIX) and (cudnn, flashinfer) == (name == BACKENDS[0], name != BACKENDS[0]),
          f'cannot verify exclusive {name} CUDA kernel execution')
    if flashinfer:
        # FlashInfer 0.7.3 MaskMode: 2 is CUSTOM, 0 is NON_CAUSAL.
        mode = 2 if padding and name==BACKENDS[1] else 0
        check(all(f'(flashinfer::maskmode){mode},' in k for k in prefill), 'unexpected FlashInfer mask mode')


def export_trials(folder, report):
    check(report['status']=='verified' and report['cases'], 'unfinished attention probe')
    rows = []
    for case in report['cases']:
        pad = case['padding']
        check(case['verified'], 'unchecked case')
        names = (*BACKENDS,PREFIX) if pad else BACKENDS
        for name in names:
            entry = case['backends'][name]
            verify_backend(name,entry['kernels'],pad)
            check(len(entry['trials'])==report['settings']['iters'], 'incomplete measurements')
        for i in range(report['settings']['iters']):
            for position,name in enumerate(trial_order(names,i),1):
                trial = case['backends'][name]['trials'][i]
                row = dict(padding=pad,iteration=i+1,position=position,backend=name)
                for key in ('cuda_ms','wall_ms','peak_extra_mib'):
                    row[key] = round(trial[key],6)
                rows.append(row)
    with (folder/'trials.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def trial_order(names, index):
    # Balance both position and direction across the three implementations.
    if len(names)==2:
        return names if index%2==0 else names[::-1]
    shift = (index//2)%len(names)
    order = names[shift:]+names[:shift]
    return order if index%2==0 else order[::-1]


def prefix_call(op, qkv, valid):
    # This synthetic, non-causal, single-request case has contiguous valid
    # keys followed by padding. Keep all Q rows and slice K/V inside timing.
    q,k,v = qkv
    return op.forward_cuda(q,k[:,:valid],v[:,:valid],None)


def profile(torch, call):
    # One independent call after timing. Record only CUDA kernel names, no tensor contents.
    activity = torch.profiler.ProfilerActivity
    with torch.profiler.profile(activities=[activity.CPU, activity.CUDA]) as prof:
        call()
        torch.cuda.synchronize()
    return sorted({e.name[:240] for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA})


def errors(torch, ref, other, valid):
    # Exclude padded query rows. Use fp32 to compare BF16 outputs.
    a, b = ref[:, :valid].float(), other[:, :valid].float()
    delta = b - a
    denom = torch.linalg.vector_norm(a).item()
    check(math.isfinite(denom) and denom > 0, 'invalid reference norm')
    return dict(relative_l2=torch.linalg.vector_norm(delta).item()/denom,
                max_abs=delta.abs().max().item(), mean_abs=delta.abs().mean().item())


def timed(torch, call, events):
    start, end = events
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    t = time.perf_counter()
    start.record()
    output = call()
    end.record()
    end.synchronize()
    wall = (time.perf_counter()-t)*1000
    peak = torch.cuda.max_memory_allocated()
    del output
    return dict(cuda_ms=start.elapsed_time(end), wall_ms=wall,
                peak_extra_mib=(peak-before)/MIB, peak_total_mib=peak/MIB)


def write(folder, result):
    tmp = folder/'result.partial'
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    tmp.replace(folder/'summary.json')


def worker(folder):
    # Only the preflighted isolated subprocess imports torch or uses CUDA.
    import torch
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.backends.cudnn_attn import CuDNNAttentionBackend
    from vllm_omni.diffusion.attention.backends.flashinfer_attn import FlashInferAttentionBackend

    report = json.loads((folder/'summary.json').read_text())
    args = report['settings']
    check(torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']=='0', 'expected GPU 0 only')
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    check(str(props.uuid).lower().removeprefix('gpu-') == report['uuid'].lower().removeprefix('gpu-'),
          'CUDA device UUID does not match physical GPU 0')
    report.update(device=props.name, torch=torch.__version__, cudnn=torch.backends.cudnn.version(),
                  omni=importlib.metadata.version('vllm-omni'), flashinfer=importlib.metadata.version('flashinfer-python'))
    write(folder,report)
    with torch.inference_mode():
        generator = torch.Generator(device='cuda').manual_seed(report['seed'])
        qkv = [torch.randn(SHAPE, dtype=torch.bfloat16, generator=generator, device='cuda') for _ in range(3)]
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        impl = {}
        # Separate wrapper and workspace for each FA2 path so alternating
        # measurements do not invalidate the other implementation's plan.
        for name, cls in zip((*BACKENDS,PREFIX), (CuDNNAttentionBackend,
                              FlashInferAttentionBackend, FlashInferAttentionBackend)):
            check(cls.get_name()==(BACKENDS[1] if name==PREFIX else name),'backend name mismatch')
            before = torch.cuda.memory_allocated()
            obj = cls.get_impl_cls()(num_heads=HEADS, num_kv_heads=HEADS, head_size=DIM,
                                     softmax_scale=DIM**-0.5, causal=False, backend_explicit=True)
            check(obj.backend_explicit, 'backend must be explicit')
            if name != BACKENDS[0]:
                check(obj.flashinfer_backend=='fa2', 'unexpected FlashInfer backend')
            impl[name] = obj
            report['init_mib'][name] = (torch.cuda.memory_allocated()-before)/MIB
        for pad in (0,*args['padding']):
            valid = ROWS-pad
            case = dict(padding=pad, valid_kv=valid, backends={}, verified=False)
            report['cases'].append(case)
            write(folder,report)
            # As in minimax_h3_blocks.py, cuDNN slices valid K/V; FlashInfer
            # receives a Boolean key mask only when the packed suffix is nonempty.
            mask = torch.arange(ROWS,device='cuda')[None] < valid if pad else None
            calls = {}
            for name in BACKENDS:
                meta = AttentionMetadata(attn_mask=mask if name==BACKENDS[1] else None,
                                         extra={'valid_kv_length':valid})
                calls[name] = lambda op=impl[name], m=meta: op.forward_cuda(*qkv,m)
            if pad:
                calls[PREFIX] = lambda valid=valid: prefix_call(impl[PREFIX], qkv, valid)
            names = tuple(calls)
            for name in names:
                print(name, 'warmup, padding',pad,flush=True)
                for _ in range(args['warmup']):
                    calls[name]()
                torch.cuda.synchronize()
                case['backends'][name] = dict(trials=[])
            for i in range(args['iters']):
                for name in trial_order(names, i):
                    case['backends'][name]['trials'].append(timed(torch,calls[name],events))
            for name in names:
                row = case['backends'][name]
                trials = row['trials']
                for key in ('cuda_ms','wall_ms','peak_extra_mib','peak_total_mib'):
                    row[key] = (max if key.startswith('peak') else median)(r[key] for r in trials)
            outputs = {name:call() for name,call in calls.items()}
            for tensor in outputs.values():
                check(tuple(tensor.shape)==SHAPE and tensor.dtype==torch.bfloat16 and
                      torch.isfinite(tensor).all().item(), 'invalid output geometry, dtype or non-finite values')
            a,b = [outputs[name] for name in BACKENDS]
            case['error'] = errors(torch,a,b,valid)
            if pad:
                case['prefix_vs_cudnn'] = errors(torch,a,outputs[PREFIX],valid)
                case['prefix_vs_mask'] = errors(torch,b,outputs[PREFIX],valid)
                case['prefix_equal_mask'] = torch.equal(b[:,:valid],outputs[PREFIX][:,:valid])
            del outputs,a,b,tensor
            for name in names:
                kernels = profile(torch,calls[name])
                case['backends'][name]['kernels'] = kernels
                write(folder,report)
                verify_backend(name,kernels,pad)
                if name!=BACKENDS[0]:
                    fi = impl[name]
                    check(fi._wrapper._backend=='fa2' and fi._sdpa_fallback is None, 'unexpected FlashInfer fallback')
            case['verified'] = True
            write(folder,report)
    report['status'] = 'verified'
    write(folder,report)


def main():
    os.umask(0o077)
    args = arguments()
    check(Path.cwd()==ROOT and ROOT.stat().st_dev!=Path('/').stat().st_dev, 'run inside project on data disk')
    check(os.environ.get('AI_PLATFORM_ROOT')==str(ROOT) and Path(sys.prefix).resolve()==ROOT/'envs/h3',
          'use bin/with-platform-env envs/h3/bin/python')
    sys.path.insert(0,str(HERE))
    from run import stamp, lock_names
    with ExitStack() as stack:
        locks = []
        for name in lock_names('numa0'):
            lock = stack.enter_context((ROOT/'locks'/(name+'.lock')).open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            locks.append(lock.fileno())
        env = environment(os.environ,args.gpu)
        subprocess.run([sys.executable,'-I','-B',ROOT/'workspace/h3/preflight.py','--gpus','0'],
                       env=env,check=True,stdout=subprocess.DEVNULL,timeout=30)
        cache = Path(env['FLASHINFER_WORKSPACE_BASE'])
        check(cache.resolve()==cache and cache.parent.stat().st_dev==ROOT.stat().st_dev, 'unexpected cache path')
        cache.mkdir(exist_ok=True)
        check(cache.stat().st_dev==ROOT.stat().st_dev, 'unexpected FlashInfer cache disk')
        env['LIBRARY_PATH'] = linker_path(cache, Path(env['CUDA_HOME']))
        uuid = subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],
                                       env=env,text=True,timeout=10).strip()
        output = ROOT/'outputs/h3/experiments'
        check(output.resolve()==output and output.stat().st_dev==ROOT.stat().st_dev, 'unexpected output disk')
        folder = output/('attention-'+stamp())
        folder.mkdir()
        print(folder,flush=True)
        write(folder,dict(status='started', source='synthetic BF16 QKV, inferred post-Ulysses shape',
                          settings=vars(args), uuid=uuid, shape=SHAPE, seed=1209, cases=[], init_mib={}))
        cmd = ['numactl','--cpunodebind=0','--membind=0',sys.executable,'-I','-B','-u','-c',
               'import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); '
               'import attention_probe; attention_probe.worker(Path(sys.argv[2]))',str(HERE),str(folder)]
        with (folder/'workers.log').open('w') as log:
            proc = subprocess.Popen(cmd,env=env,start_new_session=True,pass_fds=locks,
                                    stdout=log,stderr=subprocess.STDOUT)
            try:
                code = proc.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                code = None
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL)
                        proc.wait()
        report = json.loads((folder/'summary.json').read_text())
        if code != 0 or report['status']!='verified':
            report.update(status='timeout' if code is None else 'unavailable',exit_code=code)
            write(folder,report)
            print(report['status'],'see workers.log for diagnostic details')
            return 2
        export_trials(folder,report)
        for case in report['cases']:
            print('padding',case['padding'],'relative_l2',case['error']['relative_l2'])
            if case['padding']:
                print('prefix relative_l2',case['prefix_vs_cudnn']['relative_l2'],
                      'equal to mask on valid rows',case['prefix_equal_mask'])
            for name,row in case['backends'].items():
                print(name, {k:round(row[k],4) for k in ('cuda_ms','wall_ms','peak_extra_mib')})
        return 0


if __name__=='__main__':
    sys.exit(main())
