"""Verify E9 runs without CUDA and export per-request and matched hot-shot comparisons."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import e9_media
import e9_overlay
from e9_run import SHAPES, SHOTS, VARIANTS, plan
import precision_compare
import protocol_compare
import rank_check
from report import ensure, load
import telemetry

ORDER = '0,3,1,4'
MODES = ('default', 'boundary', *e9_overlay.MODES)
MARKER = re.compile(r'E9_TP pid=(\d+) calls=(\d+) tokens=(\d+) mode=([a-z0-9]+?)(?=E9_TP |\b)')


def settings(cfg, variant, specs):
    ensure(cfg['variant'] == variant and cfg['e9'] == specs and cfg['order'] == ORDER
           and cfg['gpu_group'] == 'numa0' and cfg['policy'] == 'default'
           and not any(cfg.get(k) for k in ('qk_study', 'tp_study', 'precision_study', 'compile_study',
                                           'diagnose', 'eager', 'trace', 'nccl_override')), 'wrong experiment')
    cmd = cfg['cmd']
    ensure(cmd[:5] == ['numactl', '--cpunodebind=0', '--membind=0', 'vllm', 'serve']
           and Path(cmd[5]).name == 'FL2VA' and '--omni' in cmd and '--lora-path' in cmd
           and not {'--enforce-eager', '--diffusion-quantization-config', '--diffusion-offload-config',
                    '--enable-diffusion-pipeline-profiler', '--quantization', '--profiler-config'}.intersection(
                        s.split('=', 1)[0] for s in cmd), 'unexpected launch')
    for flag, expected in [('--num-gpus', '4'), ('--tensor-parallel-size', '2'), ('--usp', '2'),
                           ('--ring', '1'), ('--text-encoder-tp-size', '4'), ('--vae-patch-parallel-size', '4'),
                           ('--task-type', 'fl2va'), ('--diffusion-attention-backend', 'CUDNN_ATTN'),
                           ('--lora-backend', 'peft'), ('--host', '127.0.0.1'), ('--port', '18091')]:
        ensure(cmd.count(flag) == 1 and cmd[cmd.index(flag)+1] == expected, 'unexpected '+flag)


def receipts(block, pids, mode, seq):
    found = [(int(pid), int(n), int(t), m) for pid, n, t, m in MARKER.findall(block)]
    if mode == 'default':
        ensure('E9_TP' not in block, 'unexpected default pipeline')
        return None
    ensure(len(set(pids)) == len(pids) == block.count('E9_TP') == len(found) == 4,
           f'incomplete E9 worker receipts for {seq}')
    tokens = found[0][2]
    ensure(tokens > 0 and sorted(found) == [(p, 200*seq, tokens, mode) for p in sorted(pids)],
           f'worker mode, tokens or count mismatch for {seq}')
    return tokens


def check_request(path, spec, seq, block, cmd, start):
    timing = load(path/'timing.json')
    job, req = load(path/'job.json'), load(path/'request.json')
    fields = req['fields']
    ensure(timing['variant'] == path.parent.name and timing['shot'] == spec['name']
           and timing['seq'] == seq and timing['warmup'] is spec['warmup']
           and start <= timing['start_epoch'] < timing['end_epoch']
           and abs(timing['api_s'] - (timing['end_epoch']-timing['start_epoch'])) < .01,
           'invalid timing sequence')
    image = path.parent.parent/'inputs'/Path(req['image']).name
    ensure(hashlib.sha256(image.read_bytes()).hexdigest() == req['sha256'], 'input hash mismatch')
    ensure(all(fields[k] == str(spec[k]) for k in ('width', 'height', 'num_frames'))
           and fields['guidance_scale'] == fields['true_cfg_scale'] == '1.0'
           and fields['vae_use_slicing'] == fields['vae_use_tiling'] == 'False'
           and fields['return_stage_metrics'] == 'true'
           and fields['model'] == cmd[5] and fields['fps'] == '24' and fields['num_inference_steps'] == '4'
           and fields['n'] == '1' and fields['seed'] == str(timing['seed']) and fields['flow_shift'] == '6.0'
           and json.loads(fields['lora']) == dict(name='FrameTurbo4', local_path=cmd[cmd.index('--lora-path')+1],
                                                 scale=1.0)
           and json.loads(fields['extra_params']) == dict(task='fl2va', frame_indices=[0], audio_flow_shift=3.0,
                                                       latent_upscale=False), 'incorrect replay inputs')
    frames = job['num_frames']
    width, height = spec['width'], spec['height']
    ensure(job['status'] == 'completed' and timing['job'] == job['id'] and job['fps'] == 24
           and frames == spec['num_frames'] + (5-spec['num_frames']) % 17
           and all(job[k] == fields[k] for k in ('prompt', 'model')), 'job mismatch')
    ensure(block.startswith('4 ') and re.search(rf"\bseed={int(timing['seed'])}\b", block.splitlines()[0])
           and '4/4 [' in block and f"[OmniTiming] req={timing['job']}" in block
           and f'frames={frames} frame_shape=({height}, {width}, 3)' in block and 'audio_present=True' in block,
           'missing log evidence')
    stage = job['stage_durations']['stage_0_gen_ms']/1000
    ensure(abs(timing['engine_s'] - stage) < .1 and timing['api_s'] >= job['inference_time_s'] >= stage > 0
           and timing['encode_s'] > 0, 'inconsistent stage timing')
    audio = job['metrics']['stage_metrics']['0']
    ensure(audio['audio_sample_rate'] == 32000 and audio['audio_frames'] > 0, 'missing audio metadata')
    return timing, req, frames, stage, audio['audio_frames']


def launch(folder, specs):
    cfg = load(folder/'config.json')
    settings(cfg, folder.name, specs)
    ensure(load(folder/'schedule.json') == [s['mode'] for s in specs], 'wrong schedule')
    ensure(load(folder/'preflight.json')['status'] == 'PASS', 'preflight failed')
    ranks = rank_check.check_directory(folder, ORDER)
    ensure(ranks == load(folder/'rank.json'), 'rank mismatch')
    workers = ranks['workers']
    protocol_compare.check_workers(workers, load(folder/'audit.json')['workers'], 'NCCL_PROTO', None, ORDER)
    source = e9_overlay.verify(folder)
    log = rank_check.ANSI.sub('', (folder/'server.log').read_text(errors='replace'))
    ensure(not any(k in log for k in ('Traceback (most recent call last)', 'ERROR ', 'E78_TP', 'E6_QK')),
           'server or study mismatch')
    precision_compare.evidence(log.splitlines(), workers, 'A-default')
    pids = {w['pid'] for w in workers}
    for pattern in (r'Initializing LoRAManager: .*dtype=torch\.bfloat16,',
                    r'transformer configured for lazy regional torch\.compile with dynamic=True'):
        seen = {int(m[3]) for line in log.splitlines() if re.search(pattern, line)
                and (m := rank_check.WORKER.search(line))}
        ensure(seen == pids, 'missing BF16 LoRA or compilation evidence')
    init, *blocks = log.split('Video sampling params: steps=')
    ensure('E9_TP' not in init and len(blocks) == len(specs), 'unexpected request count')
    return cfg, ranks, blocks, source


def compare(rows):
    """Paired savings on identical shots. Relative percentages use the sum of matched times."""
    index = {(r['case'], r['mode'], r['shot']): r for r in rows if not r['warmup']}
    pairs = []
    for case in SHAPES:
        shots = SHOTS if case == 'standard' else SHOTS[:2]
        contrasts = [('default', 'dual4')]
        if case == 'standard':
            contrasts = [('default', mode) for mode in MODES[1:]] + list(zip(MODES[1:], MODES[2:]))
            contrasts += [('serial4', 'dual4'), ('torch', 'dual4')]
        for base, test in contrasts:
            aa, bb = ([index[case, mode, s] for s in shots] for mode in (base, test))
            saves = [a['api_s'] - b['api_s'] for a, b in zip(aa, bb, strict=True)]
            pair = dict(case=case, base=base, test=test, n=len(shots), api_wins=sum(d > 0 for d in saves),
                        min_saved_s=round(min(saves), 4), max_saved_s=round(max(saves), 4),
                        median_saved_s=round(statistics.median(saves), 4))
            for key in ('api_s', 'stage_s', 'gpu_wh'):
                x, y = (statistics.mean(r[key] for r in batch) for batch in (aa, bb))
                pair.update({key+'_base': round(x, 6), key+'_test': round(y, 6),
                             key+'_saved': round(x-y, 6), key+'_saved_pct': round(100*(1-y/x), 4)})
            # Include warmups as a correctness check but never in the timing means.
            media = [r for r in rows if r['case'] == case and r['mode'] in (base, test)
                     and r['mode'] != 'default']
            pair['all_exact_vs_native'] = all(r[k] is True for r in media
                                               for k in ('file_equal', 'video_equal', 'audio_equal'))
            pairs.append(pair)
    return pairs


def analyze(root):
    coordinator = e9_overlay.LIB/'vllm_omni/diffusion/distributed/parallel_state.py'
    ensure(hashlib.sha256(coordinator.read_bytes()).hexdigest() ==
           '1ac64fad015d04b4efdf262c900c9e8aa75cfa35d690f3b8d10b3ce4e2fa349e', 'unexpected TP mapping')
    specs = {k: plan(k) for k in VARIANTS}
    header = load(root/'plan.json')
    ensure(header['e9'] == specs and header['variants'] == list(VARIANTS)
           and header['orders']['A'] == ORDER and header['gpu_group'] == 'numa0', 'wrong plan')
    jobs, baselines, rows, evidence = set(), {}, [], {}
    context, end = None, 0
    for name, requests in specs.items():
        folder = root/name
        cfg, ranks, blocks, source = launch(folder, requests)
        workers = ranks['workers']
        cards = [(w['index'], w['uuid'], w['pci_bus_id']) for w in workers]
        ensure(context is None or context == (cfg['cmd'], cards), 'launch or device change')
        context = cfg['cmd'], cards
        ensure(end <= cfg['start_epoch'] < cfg['ready_epoch'] and cfg['ready_s'] > 0, 'overlapping launches')
        end = cfg['ready_epoch']
        series = telemetry.read(folder/'telemetry.csv', ranks['order'])
        evidence[name] = dict(ready_s=cfg['ready_s'], source_sha256=source, devices={})
        for seq, (spec, block) in enumerate(zip(requests, blocks, strict=True), 1):
            path = folder/spec['name']
            mode, case, shot = spec['mode'], spec['case'], spec['shot']
            tokens = receipts(block, [w['pid'] for w in workers], mode, seq)
            if mode != 'default':
                ensure(tokens % 32 == 0 and (tokens == 19904 if case == 'standard' else tokens < 19904),
                       'unexpected SP row count')
            timing, req, frames, stage, audio_frames = check_request(path, spec, seq, block, cfg['cmd'], end)
            end = timing['end_epoch']
            ensure(timing['job'] not in jobs, 'duplicated job')
            jobs.add(timing['job'])
            stats, metrics = telemetry.summarize(series, timing)
            ensure(all(r['busy'] > 0 and r['peak_mib'] > 0 and math.isfinite(r['mean_w'])
                       and r['mean_w'] > 0 for r in stats.values()), 'incomplete telemetry')
            evidence[name]['devices'][spec['name']] = stats
            mp4 = path/'h3.mp4'
            media = e9_media.inspect(mp4, spec['width'], spec['height'], frames)
            ensure(media['ok'] and media['sha256'] == timing['sha256'], f"{path.name}: {media['issues']}")
            ensure(media['audio']['samples_per_channel'] == audio_frames, 'PCM sample count mismatch')
            if mode == 'default':
                if case != 'standard':
                    original = baselines['standard', shot][0]
                    resized = {**original, 'fields': {**original['fields'], **{
                        k: str(spec[k]) for k in ('width', 'height', 'num_frames')}}}
                    ensure(req == resized, 'inputs changed across shapes')
                baselines[case, shot] = req, mp4
                diff = dict.fromkeys(('file_equal', 'video_equal', 'audio_equal', 'ssim_mean', 'ssim_min',
                                      'ssim_frames', 'ssim_min_frame'))
            else:
                ref, base_video = baselines[case, shot]
                ensure(ref == req, 'request mismatch')
                diff = e9_media.compare(base_video, mp4, frames)
            rows.append(dict(case=case, mode=mode, seq=seq, shot=shot, warmup=spec['warmup'],
                             width=spec['width'], height=spec['height'], requested_frames=spec['num_frames'],
                             frames=frames, audio_samples=audio_frames, tokens_per_rank=tokens, api_s=timing['api_s'], stage_s=round(stage, 7),
                             encode_s=timing['encode_s'], **metrics, **diff))
        print(name, len(requests), 'requests checked', flush=True)
    ensure(len({v['source_sha256'] for v in evidence.values()}) == 3, 'duplicated sources')
    return dict(launches=evidence, samples=rows, pairs=compare(rows))


def table(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root.resolve()
    result = analyze(root)
    (root/'e9.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    for key in ('samples', 'pairs'):
        (root/f'e9-{key}.csv').write_text(table(result[key]))
    print(table(result['pairs']))
