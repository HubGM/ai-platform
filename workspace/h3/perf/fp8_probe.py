"""E4 offline FL2VA BF16 vs FP8 base projections, synthetic inputs, TP2 rank 0.

bin/with-platform-env envs/h3/bin/python -I -B -u workspace/h3/perf/fp8_probe.py --gpu 1
Add --backend cutlass for H3's vLLM linear path. --sp 1 models TP2 only.
No service, LoRA, bias, collectives or checkpoint conversion.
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
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from attention_probe import check, isolated_environment, timed, trial_order, write

MODEL = ROOT/'models/MiniMax-H3/FL2VA/transformer'
BLOCKS = (0, 24, 49)
PACKED = 39808
M = PACKED // 2  # default TP2 x Ulysses2
# Local (K,N) after TP2; gate/up and Q/K/V each share one packed projection.
SHAPES = {'attn.qkv_proj': (5376,10752), 'attn.out_proj': (3584,5376),
          'mlp.fc1': (5376,14336), 'mlp.fc2': (7168,5376)}
MODES = ('bf16', 'fp8_mm', 'fp8_dynamic')
SCALES = {'torch': ('local_tensor','per_tensor'), 'cutlass': ('tp_tensor','per_token')}


def arguments(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--gpu', type=int, required=True, choices=[1,3])
    cli.add_argument('--backend', choices=SCALES, default='torch')
    cli.add_argument('--sp', type=int, choices=[1,2], default=2, help='simulated Ulysses degree')
    cli.add_argument('--warmup', type=int, default=4)
    cli.add_argument('--iters', type=int, default=18)
    cli.add_argument('--timeout', type=int, default=300)
    args = cli.parse_args(argv)
    if not (1 <= args.warmup <= 50 and 6 <= args.iters <= 120 and args.iters % 6 == 0
            and 1 <= args.timeout <= 900):
        cli.error('use 1..50 warmups, 6..120 iterations in multiples of six and 1..900 seconds')
    return args


def shard(w, name, heads=56, dim=128):
    # Native H3 stores QKV per head. Pack the first half of heads as Q|K|V.
    if name == 'attn.qkv_proj':
        return w.reshape(heads,3,dim,-1)[:heads//2].transpose(0,1).reshape(-1,w.shape[1]).contiguous()
    if name == 'mlp.fc1':
        return w.reshape(2,-1,w.shape[1])[:,:w.shape[0]//4].reshape(-1,w.shape[1]).contiguous()
    check(name in ('attn.out_proj','mlp.fc2'), 'unknown row-parallel projection')
    return w[:,:w.shape[1]//2].contiguous()


def weight(torch, index, block, name, backend):
    from safetensors import safe_open
    key = f'blocks.{block}.{name}.weight'
    path = MODEL/index[key]
    check(path.resolve().parent == MODEL.resolve(), 'unexpected checkpoint shard path')
    with safe_open(str(path), framework='pt', device='cpu') as handle:
        w = handle.get_tensor(key)
        k,n = SHAPES[name]
        expected = (2*n,k) if name in ('attn.qkv_proj','mlp.fc1') else (n,2*k)
        check(w.shape == expected and w.dtype == torch.bfloat16, f'unexpected checkpoint tensor {key}')
        local = shard(w,name)
        check(local.shape == (n,k), 'TP shard shape mismatch')
        # Fp8PerTensorOnlineLinearMethod all-reduces amax across TP at load time.
        # Before slicing, the native checkpoint contains both ranks, including
        # every gate/up or Q/K/V row. Reordering leaves the global amax intact.
        amax = None
        if backend == 'cutlass':
            from vllm.model_executor.layers.quantization.utils.quant_utils import weight_amax
            amax = weight_amax(w).reshape(1).to('cuda')
        return local.to('cuda'),amax


def profile(torch, call):
    # SM120 CUTLASS can have several hundred characters before its input dtype.
    activity = torch.profiler.ProfilerActivity
    with torch.profiler.profile(activities=[activity.CPU, activity.CUDA]) as prof:
        call()
        torch.cuda.synchronize()
    return sorted({e.name[:1024] for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA})


def verify_kernels(modes, backend='torch'):
    # The SM120 cuBLASLt NVJET symbol encodes its input pair as qq.
    # Also require actual FP8 tensor types and vLLM quantizer dispatch.
    nvjet = 'nvjet_sm120_qq'
    def gemms(name):
        # Inductor includes "cutlass_scaled_mm" in the *quantizer* name too.
        return {s.lower() for s in modes[name]['kernels']
                if 'triton' not in s.lower() and
                any(tag in s.lower() for tag in ('gemm','xmma','matmul','cutlass','_mma_'))}
    bf, fp, dynamic = map(gemms, MODES)
    check(bf and fp and fp == dynamic and bf.isdisjoint(fp), 'missing or conflicting GEMM kernels')
    check(any('e4m3' in s or 'fp8' in s or 'f8f8' in s or s.startswith(nvjet) for s in fp),
          'FP8 kernel not confirmed')
    extra = set(modes['fp8_dynamic']['kernels']) - set(modes['fp8_mm']['kernels'])
    if backend == 'cutlass':
        check(all('cutlass' in s and 'e4m3' in s for s in fp), 'missing CUTLASS E4M3 GEMM')
        check(any('triton' in s.lower() and 'amax' in s.lower() for s in extra),
              'missing compiled per-token quantization kernel')
    else:
        check(backend == 'torch' and any('fp8_quant' in s.lower() for s in extra),
              'missing per-tensor activation quantization kernel')


def errors(torch, ref, out):
    a,b = ref.flatten().float(),out.flatten().float()
    na,nb = [torch.linalg.vector_norm(v).item() for v in (a,b)]
    check(all(math.isfinite(n) and n > 0 for n in (na,nb)), 'nonfinite or zero output norm')
    return dict(relative_l2=torch.linalg.vector_norm(a-b).item()/na,
                cosine=torch.dot(a,b).item()/(na*nb), finite=True)


def torch_calls(torch, quant, w, x):
    w8,sw = quant(w)
    x8,sx = quant(x)
    check(w8.dtype == x8.dtype == torch.float8_e4m3fn and sx.numel() == sw.numel() == 1,
          'expected per-tensor E4M3FN')
    wt8 = w8.t()

    def mm(a,sa):
        return torch._scaled_mm(a, wt8, scale_a=sa, scale_b=sw, out_dtype=torch.bfloat16,
                                use_fast_accum=False)

    return lambda: mm(x8,sx), lambda: mm(*quant(x))


def cutlass_calls(torch, quant, w, x, amax):
    from vllm.model_executor.kernels.linear.scaled_mm import (
        CutlassFP8ScaledMMLinearKernel, FP8ScaledMMLinearLayerConfig)
    from vllm.model_executor.layers.quantization.online.fp8 import (
        Fp8PerTensorOnlineLinearMethod, _fp8_scale)
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym, kFp8StaticTensorSym)

    activation = Fp8PerTensorOnlineLinearMethod.activation_quant_key
    check(activation == kFp8DynamicTokenSym, 'expected dynamic per-token activations')
    config = FP8ScaledMMLinearLayerConfig(
        weight_quant_key=kFp8StaticTensorSym, activation_quant_key=activation,
        weight_shape=w.shape, input_dtype=x.dtype, out_dtype=x.dtype)
    kernel = CutlassFP8ScaledMMLinearKernel(
        config, ['weight','weight_scale','input_scale','input_scale_ub'])
    layer = torch.nn.Module()
    layer.input_scale = None
    layer.weight_scale = _fp8_scale(amax)
    w8,_ = quant(w,scale=layer.weight_scale)
    layer.weight = torch.nn.Parameter(w8.t(),requires_grad=False)
    kernel.process_weights_after_loading(layer)
    x8,sx = kernel.quant_fp8(x,None,None)
    check(layer.weight.shape == w.t().shape and x8.shape == x.shape and
          layer.weight.dtype == x8.dtype == torch.float8_e4m3fn and
          sx.shape == (x.shape[0],1) and layer.weight_scale.shape == (1,),
          'unexpected CUTLASS padding, quantization dtype or scales')

    def mm():
        return kernel.apply_scaled_mm(A=x8,B=layer.weight,As=sx,Bs=layer.weight_scale,
                                      out_dtype=x.dtype,bias=None,output_shape=[x.shape[0],w.shape[0]])

    # The normal H3 runner regionally compiles the block. Restrict compilation
    # to this projection and exclude compilation itself from timed iterations.
    apply = torch.compile(kernel.apply_weights,dynamic=True)
    return mm, lambda: apply(layer,x)


def measure(torch, quant, weight_data, case, args):
    w,amax = weight_data
    gen = torch.Generator(device='cuda').manual_seed(case['seed'])
    x = torch.randn((case['m'],case['k']), device='cuda', dtype=torch.bfloat16, generator=gen)
    if args['backend']=='cutlass':
        mm,dynamic = cutlass_calls(torch,quant,w,x,amax)
    else:
        mm,dynamic = torch_calls(torch,quant,w,x)
    wt = w.t()
    calls = dict(bf16=lambda: torch.mm(x,wt), fp8_mm=mm, fp8_dynamic=dynamic)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(args['warmup']):
        for mode in trial_order(MODES,i):
            calls[mode]()
    torch.cuda.synchronize()
    modes = case['modes'] = {name:dict(trials=[]) for name in MODES}
    for i in range(args['iters']):
        for mode in trial_order(MODES,i):
            modes[mode]['trials'].append(timed(torch,calls[mode],events))
    ref = calls['bf16']()
    check(ref.shape == (case['m'],case['n']) and ref.dtype == torch.bfloat16, 'invalid BF16 output')
    for name,entry in modes.items():
        out = ref if name == 'bf16' else calls[name]()
        check(out.shape == ref.shape and out.dtype == ref.dtype, 'invalid projection output')
        entry.update(errors(torch,ref,out) if name != 'bf16' else dict(relative_l2=0.,cosine=1.,finite=True))
        del out
        for key in ('cuda_ms','wall_ms','peak_extra_mib','peak_total_mib'):
            entry[key] = (max if key.startswith('peak') else median)(t[key] for t in entry['trials'])
        entry['kernels'] = profile(torch,calls[name])


def worker(folder):
    import torch
    report = json.loads((folder/'summary.json').read_text())
    args = report['settings']
    check(args['gpu'] in (1,3) and os.environ['CUDA_VISIBLE_DEVICES'] == str(args['gpu'])
          and torch.cuda.device_count() == 1, 'expected one isolated GPU')
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    check(str(props.uuid).lower().removeprefix('gpu-') == report['uuid'].lower().removeprefix('gpu-'),
          'GPU UUID mismatch')
    from vllm._custom_ops import scaled_fp8_quant
    report.update(device=props.name, torch=torch.__version__, cuda=torch.version.cuda,
                  vllm=importlib.metadata.version('vllm'))
    index = json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
    with torch.inference_mode(), ExitStack() as stack:
        backend = args['backend']
        if backend == 'cutlass':
            from vllm.config import CompilationConfig, DeviceConfig, VllmConfig, set_current_vllm_config
            # Same compilation defaults as create_base_diffusion_vllm_config.
            config = VllmConfig(compilation_config=CompilationConfig(),
                                device_config=DeviceConfig(device=torch.device('cuda',0)))
            stack.enter_context(set_current_vllm_config(config))
            report['custom_ops'] = config.compilation_config.custom_ops
        for block in BLOCKS:
            for name,(k,n) in SHAPES.items():
                case = dict(block=block,projection=name,m=PACKED//args['sp'],k=k,n=n,seed=1209+len(report['cases']))
                report['cases'].append(case)
                print('measuring', block, name, flush=True)
                measure(torch,scaled_fp8_quant,weight(torch,index,block,name,backend),case,args)
                write(folder,report)
                verify_kernels(case['modes'],backend)
    report['status'] = 'verified'
    write(folder,report)


def export_trials(folder, report):
    check(report['status']=='verified' and [(c['block'],c['projection']) for c in report['cases']]
          == [(b,p) for b in BLOCKS for p in SHAPES], 'incomplete FP8 probe')
    rows = []
    count = report['settings']['iters']
    # Reports generated before CUTLASS support were torch and TP2 x SP2.
    backend = report['settings'].get('backend','torch')
    sp = report['settings'].get('sp',2)
    check(backend in SCALES and sp in (1,2), 'unsupported backend or Ulysses degree')
    weight_scale,activation_scale = SCALES[backend]
    for case in report['cases']:
        modes = case['modes']
        check(case['m']==PACKED//sp and (case['k'],case['n'])==SHAPES[case['projection']],
              'incorrect local projection dimensions')
        verify_kernels(modes,backend)
        check(all(len(modes[name]['trials'])==count and modes[name]['finite'] for name in MODES),
              'incomplete or invalid trials')
        for i in range(count):
            for pos,name in enumerate(trial_order(MODES,i),1):
                row = {k:case[k] for k in ('block','projection','m','k','n','seed')}
                row.update(backend=backend,sp=sp,weight_scale=weight_scale,activation_scale=activation_scale,
                           iteration=i+1,position=pos,mode=name)
                entry = modes[name]
                for key in ('cuda_ms','wall_ms','peak_extra_mib'):
                    row[key] = round(entry['trials'][i][key],6)
                row.update({k:entry[k] for k in ('relative_l2','cosine','finite')})
                rows.append(row)
    with (folder/'trials.csv').open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    os.umask(0o077)
    args = arguments()
    check(Path.cwd()==ROOT and ROOT.stat().st_dev!=Path('/').stat().st_dev, 'run on the project data disk')
    check(os.environ.get('AI_PLATFORM_ROOT')==str(ROOT) and Path(sys.prefix).resolve()==ROOT/'envs/h3',
          'use bin/with-platform-env envs/h3/bin/python')
    from run import stamp, lock_names, smi
    env = isolated_environment(os.environ,args.gpu)
    env['TORCHINDUCTOR_COMPILE_THREADS'] = '1'
    output = ROOT/'outputs/h3/experiments'
    for path in (ROOT/'cache',ROOT/'tmp',output):
        check(path.resolve()==path and path.stat().st_dev==ROOT.stat().st_dev, 'unexpected cache/output disk')
    with ExitStack() as stack:
        locks = []
        for name in lock_names('pair34' if args.gpu==3 else 'numa0'):
            lock = stack.enter_context((ROOT/'locks'/(name+'.lock')).open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            locks.append(lock.fileno())
        subprocess.run([sys.executable,'-I','-B',ROOT/'workspace/h3/preflight.py','--gpus',str(args.gpu),
                        '--require-model'],env=env,check=True,stdout=subprocess.DEVNULL,timeout=30)
        uuid = smi('gpu=uuid',str(args.gpu)).strip()
        folder = output/('fp8-'+stamp())
        folder.mkdir()
        print(folder,flush=True)
        write(folder,dict(status='started',settings=vars(args),uuid=uuid,cases=[],
                          source='FL2VA BF16 TP2 rank 0, synthetic normal BF16 activations, no LoRA'))
        cmd = ['numactl','--cpunodebind=0','--membind=0',sys.executable,'-I','-B','-u','-c',
               'import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); '
               'import fp8_probe; fp8_probe.worker(Path(sys.argv[2]))',str(HERE),str(folder)]
        with (folder/'workers.log').open('w') as log:
            try:
                code = subprocess.run(cmd,env=env,pass_fds=locks,stdout=log,stderr=subprocess.STDOUT,
                                      timeout=args.timeout).returncode
            except subprocess.TimeoutExpired:
                code = None
        report = json.loads((folder/'summary.json').read_text())
        if code != 0 or report['status'] != 'verified':
            report.update(status='timeout' if code is None else 'unavailable',exit_code=code)
            write(folder,report)
            print(report['status'],'see workers.log')
            return 2
        export_trials(folder,report)
        for case in report['cases']:
            print(case['block'],case['projection'],{k:round(v['cuda_ms'],4) for k,v in case['modes'].items()})
        return 0


if __name__ == '__main__':
    sys.exit(main())
