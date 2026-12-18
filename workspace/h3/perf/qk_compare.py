"""Offline validation of paired E6 and E7/E8 H3 launches and per-request worker receipts."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import gallery
import precision_compare
import protocol_compare as single
import protocol_repeat as repeat
import rank_check
from report import SCENES, SHOTS, ensure, load

BASE, TEST = single.BASE, 'A-qk'

TP_TESTS = ('A-single4','A-dual4')


def settings(plan, configs, candidate=TEST):
    group = plan['gpu_group']
    ensure(candidate == TEST or candidate in TP_TESTS, 'unexpected candidate')
    tp = candidate in TP_TESTS
    ensure(group == 'numa0' or (group == 'pair34' and not tp), 'unexpected study group')
    order = precision_compare.PRECISION_GROUPS[group]['A']
    count = '2' if group == 'pair34' else '4'
    ensure(plan['variants'] in ([BASE,candidate],[candidate,BASE]) and plan['orders']['A'] == order and
           plan['warmups'] == 2 and plan['measured'] == 3, 'expected two groups with 2+3 shots')
    for cfg in (plan,*configs.values()):
        flags = ((not cfg.get('qk_study') and cfg.get('tp_study') == candidate[2:]) if tp else
                 (cfg.get('qk_study') is True and not cfg.get('tp_study')))
        ensure(flags and cfg['gpu_group'] == group and
               not any(cfg.get(k) for k in ('precision_study','compile_study','trace','diagnose','protocol',
                                             'nccl_override','control','eager')), 'unexpected mode')
    cmd = configs[BASE]['cmd']
    for name in (BASE,candidate):
        cfg = configs[name]
        ensure(cfg['variant'] == name and cfg['order'] == order and cfg['policy'] == 'default'
               and cfg['cmd'] == cmd, 'launch mismatch')
    ensure(cmd[:3] == ['numactl','--cpunodebind=0','--membind=0'] and Path(cmd[3]).name == 'vllm'
           and cmd[4] == 'serve' and Path(cmd[5]).name == 'FL2VA' and '--omni' in cmd and '--lora-path' in cmd
           and not {'--diffusion-quantization-config','--quantization','--enforce-eager','--profiler-config',
                    '--enable-diffusion-pipeline-profiler'}.intersection(
                        s.split('=',1)[0] for s in cmd), 'unexpected baseline')
    offload = '--diffusion-offload-config'
    ensure(cmd.count(offload) == int(count == '2') and not any(s.startswith(offload+'=') for s in cmd)
           and (count == '4' or json.loads(cmd[cmd.index(offload)+1]) ==
                {'mode':'layer','components':['text_encoder']}), 'unexpected offload')
    for flag,value in [('--num-gpus',count),('--tensor-parallel-size',str(int(count)//2)),('--usp','2'),('--ring','1'),
                       ('--text-encoder-tp-size',count),('--vae-patch-parallel-size',count),('--task-type','fl2va'),
                       ('--lora-backend','peft'),('--diffusion-attention-backend','CUDNN_ATTN')]:
        ensure(cmd.count(flag) == 1 and cmd[cmd.index(flag)+1] == value, f'unexpected {flag}')
    return order


def evidence(log, workers, name, candidate=TEST):
    """Attribute one cumulative count per worker to each of the five API requests."""
    ensure(candidate in (TEST,*TP_TESTS) and name in (BASE,candidate),'unknown experiment')
    marker,other = ('E6_QK','E78_TP') if candidate==TEST else ('E78_TP','E6_QK')
    # Separate workers may append adjacent receipts before the newline.
    call = re.compile(rf'{marker} pid=(\d+) calls=(\d+) tokens=(\d+)(?={marker} |\b)')
    ensure(other not in log and (candidate==TEST or len(workers)==4),'unexpected study markers')
    pids = sorted(w['pid'] for w in workers)
    init,*requests = rank_check.ANSI.sub('',log).split('Video sampling params: steps=')
    ensure(len(pids) == len(set(pids)) in (2,4) and len(requests) == len(SHOTS) and marker not in init,
           'unexpected workers, request count or early pipeline call')
    for seq,block in enumerate(requests,1):
        expected = [(pid,200*seq,19904) for pid in pids] if name == candidate else []
        found = sorted(tuple(map(int,m)) for m in call.findall(block))
        ensure(found == expected and block.count(marker) == len(expected), f'{name} receipts request {seq}')
    # Both launches must have the same unquantized AdaLN and LoRA behavior.
    precision_compare.evidence(log.splitlines(), workers, BASE)
    return 200*len(requests) if name == candidate else 0


def attach_stage_times(folder, batch):
    # OmniTiming reports engine seconds rounded to two decimals. Keep unrounded job data separately.
    for shot,t in batch.items():
        job = load(folder/shot/'job.json')
        duration = job['stage_durations']['stage_0_gen_ms']
        ensure(job['id'] == t['job'] and 0 < duration <= t['api_s']*1000 and
               abs(duration - t['engine_s']*1000) < 100, 'invalid stage timing')
        t['stage0_ms'] = duration


def analyze(root, *, tp=False):
    plan = load(root/'plan.json')
    if tp:
        import tp_overlay as overlay
        candidate = 'A-'+str(plan.get('tp_study'))
        ensure(candidate in TP_TESTS, 'expected a TP schedule')
    else:
        import qk_overlay as overlay
        candidate = TEST
    configs = {name:load(root/name/'config.json') for name in (BASE,candidate)}
    order = settings(plan,configs,candidate)
    samples, summaries, cards = {}, {}, []
    end = 0
    for name in plan['variants']:
        folder, cfg = root/name, configs[name]
        ranks = rank_check.check_directory(folder, order, tp_size=1 if cfg['gpu_group']=='pair34' else 2)
        ensure(ranks == load(folder/'rank.json'), 'rank verification failed')
        workers = ranks['workers']
        cards.append([(w['index'],w['uuid'],w['pci_bus_id']) for w in workers])
        ensure(cards[0] == cards[-1], 'physical devices changed')
        single.check_workers(workers,load(folder/'audit.json')['workers'],'NCCL_PROTO',None,order)
        digest = overlay.verify(folder)
        calls = evidence((folder/'server.log').read_text(errors='replace'),workers,name,candidate)
        batch = samples[name] = single.inspect(folder,ranks['order'])
        attach_stage_times(folder,batch)
        ensure(end <= cfg['start_epoch'] < cfg['ready_epoch'] <= batch['warm1']['start_epoch']
               and cfg['ready_s'] > 0, 'overlapping launches or invalid startup')
        end = max(r['end_epoch'] for r in batch.values())
        summaries[name] = dict(**single.summary(batch), ready_s=cfg['ready_s'], source_sha256=digest,
                               **{('tp_calls_per_worker' if tp else 'qk_calls_per_worker'): calls})
    a,b = samples[BASE],samples[candidate]
    ensure(summaries[BASE]['source_sha256'] != summaries[candidate]['source_sha256'], 'identical overlay receipts')
    ensure(len({r['job'] for batch in samples.values() for r in batch.values()}) == 2*len(SHOTS),
           'duplicated job IDs')
    ensure(all(a[s]['seq']+b[s]['seq']==8 for s in SCENES), 'expected reverse order of the three hot shots')
    pairs = single.pair(root,a,b)
    for row in pairs:
        shot = row['shot']
        base, test = a[shot]['stage0_ms'], b[shot]['stage0_ms']
        row.update(stage0_ms_base=round(base,5), stage0_ms_test=round(test,5),
                   stage0_ms_saved=round(base-test,5),
                   outside_stage0_ms_saved=round(row['api_s_saved']*1000-(base-test),5))
    totals = repeat.totals(pairs)
    for key in ('stage0_ms','outside_stage0_ms'):
        totals[key] = dict(saved=round(sum(row[key+'_saved'] for row in pairs),5))
    equal = {shot:a[shot]['sha256']==b[shot]['sha256'] for shot in SHOTS}
    return dict(ok=True, base=BASE, test=candidate, summary=summaries, samples=samples, paired=pairs,
                launch_order=plan['variants'], order=order, totals=totals, file_equal=equal)


def public_csv(result):
    rows = []
    for pair in result['paired']:
        row = repeat.public_row(1,result,pair['shot'],pair)
        del row['round']
        for key in ('stage0_ms_base','stage0_ms_test','stage0_ms_saved','outside_stage0_ms_saved'):
            row[key] = pair[key]
        rows.append(row)
    return repeat.public_csv(rows)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root = parser.parse_args().root.resolve()
    result = analyze(root)
    table = public_csv(result)
    (root/'qk.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (root/'qk.csv').write_text(table,newline='')
    gallery.build_protocol(root,qk=True)
    print('hot totals',result['totals'])
    print('matching MP4s',result['file_equal'])
