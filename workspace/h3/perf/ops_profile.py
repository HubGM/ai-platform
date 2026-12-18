"""E5 CPU-only attribution for a verified four-rank FL2VA BF16 FrameTurbo4 trace."""
import argparse
from collections import defaultdict, namedtuple
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
if __name__ == '__main__':
    sys.path.insert(0, str(HERE))
import rank_check
import trace_stats

Kernel = namedtuple('Kernel', 'start us name grid family op')
NORM = '_rms_norm_indexed_scale_shift_kernel'
ROPE = '_rms_norm_rope_kernel'
GATE_NORM = '_indexed_gate_rms_norm_scale_shift_kernel'
GATE = '_indexed_gate_kernel'
TRITON = {NORM, ROPE, GATE_NORM, GATE, '_indexed_scale_shift_kernel', '_bmm_outer_product_kernel'}
INDUCTOR = {'triton_per_fused__to_copy_mean_mul_pow_rsqrt_split_with_sizes_view_0',
            'triton_per_fused__to_copy_mean_mul_pow_rsqrt_split_with_sizes_view_1',
            'triton_poi_fused_add_0', 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0',
            'triton_red_fused__to_copy_mean_mul_pow_rsqrt_0'}


def classify(name, args):
    """Only these labels go into published tables. Keep raw symbols in local JSON."""
    if name.startswith('nccl'):
        kind = args.get('Collective name')
        if (kind, args.get('In msg nelems')) in {('allreduce',107003904), ('all_to_allv',71335936)}:
            return 'NCCL', kind+'_'+str(args['In msg nelems'])
        allowed = ('allreduce','all_to_allv','_allgather_base','all_gather','barrier','broadcast')
        return 'NCCL', kind if kind in allowed else 'unspecified'
    if name in TRITON:
        return 'Triton', name
    if name.startswith('triton_'):
        return 'Inductor', name if name in INDUCTOR else 'unclassified'
    if name.startswith('cudnn_generated_') and 'sdpa' in name:
        return 'attention', 'cudnn_sdpa'
    if 'pytorch_flash::flash_fwd' in name:
        return 'attention', 'pytorch_flash'
    if name.startswith('void cutlass::') and 'gemm' in name:
        for dtype in ('bf16','f16'):
            if 'tensorop_'+dtype+'_' in name:
                return 'GEMM', 'cutlass_'+dtype
        return 'GEMM', 'cutlass_other'
    if 'vllm::act_and_mul_kernel' in name and 'vllm::silu_kernel' in name:
        return 'activation', 'vllm_silu_mul'
    if 'direct_copy_kernel_cuda' in name and 'BFloat16' in name:
        return 'copy', 'direct_copy_bf16'
    if 'copy_kernel_cuda' in name or 'CatArrayBatchedCopy' in name:
        return 'copy', 'aten_copy_or_cat'
    if 'layer_norm_kernel' in name:
        return 'normalization', 'layer_norm'
    if 'elementwise_kernel' in name:
        return 'elementwise', 'aten_elementwise'
    if 'implicit_gemm' in name or 'conv_depthwise' in name:
        return 'convolution', 'implicit_gemm_or_depthwise'
    return 'other', 'unclassified'


# Trace has no tensor shapes. Infer a role only after checking the complete
# 36-launch pattern in timestamp order against the TP2 x Ulysses2 block.
def gemm(role, x, y):
    return ('cutlass_bf16', (x,y,1), role)


def adapter(role, x, y):
    return [gemm(role+'_lora_a',x,1), gemm(role+'_lora_b',1248,y)]


def exchange(role):
    return [('direct_copy_bf16',(139328,1,1),'pack_'+role),
            ('all_to_allv_71335936',(4,1,1),'all_to_all_'+role)]


REDUCE = ('allreduce_107003904',(4,1,1),'')
BLOCK = [
    (NORM,(19904,1,1),''), gemm('qkv',2488,11), *(adapter('qkv',312,2)*3),
    (ROPE,(19904,4,1),''), (ROPE,(19904,4,1),''),
    *exchange('q'), *exchange('k'), *exchange('v'), ('cudnn_sdpa',(311,14,1),''),
    *exchange('output'), ('direct_copy_bf16',(139328,1,1),'unpack_output'),
    gemm('out_proj',624,11), *adapter('out_proj',311,3), REDUCE,
    (GATE_NORM,(19904,1,1),''), gemm('fc1',2488,14), *(adapter('fc1',312,4)*2),
    ('vllm_silu_mul',(19904,1,1),''), gemm('fc2',2488,6), *adapter('fc2',312,3),
    REDUCE, (GATE,(19904,1,1),'')
]


def assign(kernels):
    starts = [i for i,k in enumerate(kernels) if k.op==NORM and k.grid==(19904,1,1)]
    if len(starts) != 50*4:
        raise ValueError('expected 50 DiT blocks per step, four steps')
    labels = {}
    for i in starts:
        for offset,(op,grid,role) in enumerate(BLOCK):
            j = i+offset
            if j >= len(kernels) or (kernels[j].op, kernels[j].grid) != (op,grid):
                raise ValueError(f'unknown DiT sequence at kernel {j}, expected {op} {grid}')
            labels[j] = role or op
    return labels


def read(events, rank):
    origin = None
    for e in events:
        if e.get('cat')!='kernel' or e.get('ph')!='X':
            continue
        a = e['args']
        grid = tuple(a['grid'])
        # Subtract ijson's exact decimal timestamps first. Casting the large
        # absolute clock before subtracting loses nanoseconds on each launch.
        if origin is None:
            origin = e['ts']
        us, start = float(e['dur']), float(e['ts']-origin)
        if (a['device']!=rank or len(grid)!=3 or any(type(x)!=int or x<=0 for x in grid)
                or not math.isfinite(start+us) or us<0):
            raise ValueError('invalid kernel event')
        if us:
            name = sys.intern(e['name'])
            yield Kernel(start,us,name,grid,*classify(name,a))


def metrics(items, total):
    times = [k.us for k in items]
    summed = math.fsum(times)
    busy = trace_stats.length(trace_stats.merged((k.start,k.start+k.us) for k in items))
    return dict(calls=len(items), sum_ms=round(summed/1000,5), union_ms=round(busy/1000,5),
                pct_of_sum=round(100*summed/total,5), median_us=round(median(times),4))


def aggregate(kernels, reference):
    kernels.sort(key=lambda k:k.start)
    labels = assign(kernels)
    total = math.fsum(k.us for k in kernels)
    identity = dict(rank=reference['rank'], gpu=reference['gpu'])
    summary = metrics(kernels,total)
    # The older independent trace_stats union uses absolute float clocks.
    if len(kernels)!=reference['kernels'] or abs(summary['union_ms']-reference['full']['busy_ms'])>.01:
        raise ValueError('count or union differs from trace_stats')
    span = (max(k.start+k.us for k in kernels)-kernels[0].start)/1000
    summary = dict(**identity, **summary, span_ms=round(span,5), gap_ms=round(span-summary['union_ms'],5),
                   block_kernels=len(labels), block_sum_ms=round(math.fsum(kernels[j].us for j in labels)/1000,5))
    families, operators, symbols = defaultdict(list), defaultdict(list), defaultdict(list)
    for i,k in enumerate(kernels):
        scope = 'DiT_inferred' if i in labels else 'unassigned'
        op = labels.get(i,k.op)
        families[k.family].append(k)
        operators[scope,k.family,op].append(k)
        symbols[scope,k.family,op,k.name,k.grid].append(k)
    rows = [dict(**identity,family=f,**metrics(items,total)) for f,items in families.items()]
    ops = []
    for (s,f,o),items in operators.items():
        grids = {k.grid for k in items}
        grid = 'x'.join(map(str,items[0].grid)) if len(grids)==1 else 'multiple'
        ops.append(dict(**identity,scope=s,family=f,operator=o,grid=grid,**metrics(items,total)))
    detail = [dict(**identity,scope=s,family=f,operator=o,symbol=n,grid=g,**metrics(items,total))
              for (s,f,o,n,g),items in symbols.items()]
    for table in (rows,ops,detail):
        table.sort(key=lambda x:-x['sum_ms'])
    return summary,rows,ops,detail


def analyze(folder):
    import ijson
    def load(name):
        return json.loads((folder/name).read_text())

    config, capture = load('config.json'), load('capture.json')
    ranks = rank_check.check_directory(folder,config['order'])
    args = config['cmd']
    request = load('bowl/request.json')['fields']
    if (ranks!=load('rank.json') or not config['trace'] or capture['shot']!='bowl' or
            any('quantization' in x for x in args) or
            request['num_inference_steps']!='4' or json.loads(request['lora'])['name']!='FrameTurbo4' or
            Path(request['model']).name!='FL2VA'):
        raise ValueError('expected four-rank FL2VA FrameTurbo4 baseline')
    # Reuse the existing independent file hash, job, device, and clock checks.
    reference = trace_stats.analyze(folder)
    result = dict(ranks=[],families=[],operators=[],grids=[])
    for entry in capture['traces']:
        rank = entry['rank']
        with (folder/entry['file']).open('rb') as stream:
            kernels = list(read(ijson.items(stream,'traceEvents.item'),rank))
        summary, families, ops, grids = aggregate(kernels,reference['ranks'][rank])
        result['ranks'].append(summary)
        result['families'].extend(families)
        result['operators'].extend(ops)
        result['grids'].extend(grids)
    return result


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    args = parser.parse_args()
    result = analyze(args.folder)
    output = HERE.parents[2]/'outputs/h3/experiments'/datetime.now(timezone.utc).strftime('ops-%Y%m%dT%H%M%SZ')
    output.mkdir()
    for table in ('ranks','families','operators'):
        rows = result[table]
        with (output/(table+'.csv')).open('x',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    (output/'grids.json').write_text(json.dumps(result['grids'],indent=2)+'\n')
    print(output)


if __name__ == '__main__':
    main()
