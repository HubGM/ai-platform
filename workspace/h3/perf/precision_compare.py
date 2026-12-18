"""Check H3 E4 BF16 vs online FP8 runs offline and build a private comparison page."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import gallery
import protocol_compare as single
import protocol_repeat as repeat
import rank_check
import telemetry
from run import PRECISION_GROUPS
from report import SCENES, SHOTS, ensure, load

BASE, TEST = single.BASE, 'A-fp8'
FP8 = {'transformer': {'method': 'fp8', 'activation_scheme': 'dynamic'}}
QUANT = '--diffusion-quantization-config'
SELECTED = re.compile(r'Selected (\w*FP8\w*Kernel) for Fp8PerTensorOnlineLinearMethod\b', re.I)
STREAMED = re.compile(r'Stream-offloaded (\d+) online-quantized layers to CPU during weight loading')


def settings(plan, configs):
    ensure(plan['precision_study'] is True and plan['variants'] in ([BASE, TEST], [TEST, BASE]) and
           plan['warmups'] == 2 and plan['measured'] == 3, 'expected two E4 groups with 2+3 shots')
    group = plan['gpu_group']
    order = plan['orders']['A']
    ensure(group in PRECISION_GROUPS and order == PRECISION_GROUPS[group]['A'], 'unexpected GPU group')
    for name in (BASE, TEST):
        cfg = configs[name]
        ensure(cfg.get('precision_study') is True and cfg['variant'] == name and cfg['order'] == order and
               cfg['policy'] == 'default' and cfg['gpu_group'] == group, 'configuration mismatch')
        ensure(not any(cfg.get(k) or plan.get(k) for k in
                       ('trace','diagnose','eager','protocol','control','compile_study','nccl_override')),
               'unexpected extra experiment mode')
    cmd, candidate = configs[BASE]['cmd'], configs[TEST]['cmd']
    node = '1' if group == 'numa1' else '0'
    count = '2' if group == 'pair34' else '4'
    ensure(cmd[:5] == ['numactl','--cpunodebind='+node,'--membind='+node,'vllm','serve'] and
           Path(cmd[5]).name == 'FL2VA' and '--omni' in cmd and '--lora-path' in cmd and
           not {QUANT,'--quantization','--enforce-eager','--profiler-config',
                '--enable-diffusion-pipeline-profiler'}.intersection(arg.split('=',1)[0] for arg in cmd),
           'unexpected baseline launch')
    ensure(candidate[:-2] == cmd and candidate[-2] == QUANT and json.loads(candidate[-1]) == FP8,
           'expected only dynamic transformer FP8')
    for flag, value in [('--num-gpus',count), ('--tensor-parallel-size','2'), ('--usp',str(int(count)//2)),
                        ('--ring','1'), ('--text-encoder-tp-size',count), ('--vae-patch-parallel-size',count),
                        ('--task-type','fl2va'), ('--lora-backend','peft'), ('--diffusion-attention-backend','CUDNN_ATTN')]:
        ensure(cmd.count(flag) == 1 and cmd[cmd.index(flag)+1] == value, f'unexpected {flag}')
    offload = '--diffusion-offload-config'
    ensure(cmd.count(offload) == int(count == '2') and (count == '4' or
           json.loads(cmd[cmd.index(offload)+1]) == {'mode':'layer','components':['text_encoder']}),
           'unexpected offload policy')
    return order


def evidence(lines, workers, name):
    """Kernel selection is logged once globally. AdaLN and Turbo adapter lines are per process."""
    pids = {w['pid'] for w in workers}
    adapters, offloaded, kernels, components = set(), set(), set(), set()
    streamed = {}
    for raw in lines:
        line = rank_check.ANSI.sub('',raw)
        if 'Per-component quantization: ' in line:
            components.add(line.split('Per-component quantization: ',1)[1].strip())
        worker = rank_check.WORKER.search(line)
        if not worker:
            continue
        pid = int(worker[3])
        if 'task=fl2v, 4 denoiser forwards' in line and 'rank=128 alpha=8,' in line:
            adapters.add(pid)
        if 'MiniMax H3 AdaLN weights remain on CPU' in line:
            offloaded.add(pid)
        count = STREAMED.search(line)
        if count:
            streamed[pid] = int(count[1])
        kernel = SELECTED.search(line)
        if kernel:
            ensure(pid in pids, 'unknown FP8 worker')
            kernels.add(kernel[1])
    ensure(adapters == pids, f'{name} incomplete FrameTurbo4 evidence')
    ensure(components == ({"{'transformer': 'fp8'}"} if name == TEST else set()), 'wrong quantized components')
    ensure(offloaded == (pids if name == BASE else set()), f'{name} unexpected AdaLN offload evidence')
    ensure(bool(kernels) == (name == TEST), f'{name} unexpected or missing online FP8 kernel')
    if name == TEST and len(workers) == 2:
        ensure(streamed.keys() == pids and len(set(streamed.values())) == 1 and min(streamed.values()) > 0,
               'incomplete or inconsistent online quantization during loading')
    return dict(fp8_kernels=sorted(kernels), cpu_adaln_workers=len(offloaded), adapter_workers=len(adapters),
                streamed_quant_layers=[streamed.get(w['pid']) for w in workers])


def launch_stats(series, cfg, batch):
    """Account for weight conversion and allocator peaks before hot requests."""
    start, ready = cfg['start_epoch'], cfg['ready_epoch']
    loading = []
    for samples in series.values():
        window = [s for s in samples if start <= s[0] <= ready]
        times = [start, *(s[0] for s in window), ready]
        ensure(window and max(b-a for a,b in zip(times,times[1:])) <= 2, 'startup telemetry gap')
        loading.append(max(s[1] for s in window))
    return dict(loading_peak_mib=int(max(loading)),
                session_peak_mib=int(max(s[1] for rows in series.values() for s in rows)),
                launch_to_first_download_s=round(batch['warm1']['end_epoch']-start,4),
                launch_to_fifth_download_s=round(max(t['end_epoch'] for t in batch.values())-start,4))


def analyze(root):
    plan = load(root/'plan.json')
    configs = {name:load(root/name/'config.json') for name in (BASE, TEST)}
    order = settings(plan, configs)
    cards, samples, summaries = [], {}, {}
    last_end = 0
    for name in plan['variants']:
        folder, cfg = root/name, configs[name]
        ranks = rank_check.check_directory(folder, order)
        ensure(ranks == load(folder/'rank.json'), 'rank verification failed')
        workers = ranks['workers']
        cards.append([(w['index'],w['uuid'],w['pci_bus_id']) for w in workers])
        ensure(cards[0] == cards[-1], 'physical devices changed')
        single.check_workers(workers, load(folder/'audit.json')['workers'], 'NCCL_PROTO', None, order)
        with (folder/'server.log').open(errors='replace') as stream:
            receipt = evidence(stream, workers, name)
        batch = samples[name] = single.inspect(folder, ranks['order'])
        ensure(last_end <= cfg['start_epoch'] < cfg['ready_epoch'] <= batch['warm1']['start_epoch'] and
               cfg['ready_s'] > 0, 'group or startup timing mismatch')
        last_end = max(r['end_epoch'] for r in batch.values())
        warm = {s:{k:batch[s][k] for k in ('engine_s','api_s','peak_mib')} for s in SHOTS[:2]}
        phases = launch_stats(telemetry.read(folder/'telemetry.csv',ranks['order']), cfg, batch)
        summaries[name] = dict(**single.summary(batch), **receipt, ready_s=cfg['ready_s'], warmups=warm, **phases)
    ensure(all(samples[BASE][s]['seq'] + samples[TEST][s]['seq'] == 8 for s in SCENES),
           'expected opposite hot-shot order')
    ensure(len({r['job'] for batch in samples.values() for r in batch.values()}) == 2*len(SHOTS),
           'duplicated job IDs')
    pairs = single.pair(root, samples[BASE], samples[TEST])
    return dict(ok=True, base=BASE, test=TEST, summary=summaries, samples=samples, paired=pairs,
                override=FP8, launch_order=plan['variants'], order=order, totals=repeat.totals(pairs))


def startup_csv(report):
    rows = []
    for i,name in enumerate(report['launch_order'], 1):
        s = report['summary'][name]
        rows.append(dict(launch=i, variant=name, ready_s=s['ready_s'],
                         first_api_s=s['warmups']['warm1']['api_s'], second_api_s=s['warmups']['warm2']['api_s'],
                         launch_to_first_download_s=s['launch_to_first_download_s'],
                         launch_to_fifth_download_s=s['launch_to_fifth_download_s'],
                         loading_peak_mib=s['loading_peak_mib'], hot_peak_mib=s['peak_mib'],
                         session_peak_mib=s['session_peak_mib']))
    return repeat.public_csv(rows)


def public_csv(report):
    rows = []
    for pair in report['paired']:
        shot = pair['shot']
        row = repeat.public_row(1, report, shot, pair)
        del row['round']
        frame = report['samples'][TEST][shot]['media']['vs_default']['ssim_min_frame']
        ensure(type(frame) is int and 0 <= frame < row['ssim_frames'], 'invalid SSIM frame')
        row['ssim_min_frame'] = frame
        for name, side in [(BASE,'base'), (TEST,'test')]:
            rms = report['samples'][name][shot]['media']['audio']['rms_dbfs']
            ensure(math.isfinite(rms), 'invalid RMS')
            row['audio_rms_dbfs_'+side] = rms
        row['audio_delta_db'] = round(row['audio_rms_dbfs_test']-row['audio_rms_dbfs_base'],3)
        rows.append(row)
    return repeat.public_csv(rows)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root.resolve()
    result = analyze(root)
    table = public_csv(result)
    (root/'precision.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (root/'precision.csv').write_text(table,newline='')
    (root/'startup.csv').write_text(startup_csv(result),newline='')
    gallery.build_protocol(root,precision=True)
    for name, summary in result['summary'].items():
        print(name,summary)
    print('hot totals',result['totals'])
