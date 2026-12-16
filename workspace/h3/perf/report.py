"""Verify complete E1 data and compute paired numbers offline. No GPU calls."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median

import rank_check
import telemetry

SCENES = ('bowl','aerial','keeper')
SHOTS = ('warm1','warm2',*SCENES)
LABELS = dict(bowl='庭院', aerial='俯拍海面', keeper='人物特写')
ORDERS = {'A':'5,8,6,9', 'B':'5,6,8,9'}
COMPARISONS = (('A-default','B-default'),('A-LOC','B-LOC'),
               ('A-default','A-LOC'),('B-default','B-LOC'))


def load(file):
    return json.loads(file.read_text())


def ensure(condition, msg):
    if not condition:
        raise ValueError(msg)


def export(folder, stem, rows):
    with (folder/(stem+'.csv')).open('w',newline='') as stream:
        table = csv.DictWriter(stream,fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def inspect(folder, expected, reference):
    variant = folder.name
    order, policy = variant.split('-')
    config = load(folder/'config.json')
    ensure(config['order']==ORDERS[order] and config['policy']==policy and config['variant']==variant,variant)
    ensure(config['cmd']==expected and '--enable-diffusion-pipeline-profiler' not in expected, 'launch mismatch')
    ensure(load(folder/'preflight.json')['status']=='PASS', 'preflight')
    ranks = rank_check.check_directory(folder,config['order'])
    ensure(ranks==load(folder/'rank.json'), 'rank mismatch')
    audit = load(folder/'audit.json')['workers']
    ensure([(w['pid'],w['index']) for w in ranks['workers']]==[(w['pid'],w['gpu']) for w in audit],'worker identity')
    for worker in audit:
        env = worker['env']
        ensure(env['CUDA_VISIBLE_DEVICES']==config['order'] and
               env['NCCL_P2P_LEVEL']==(None if policy=='default' else 'LOC') and
               not any(v for k,v in env.items() if k.startswith('NCCL_') and k!='NCCL_P2P_LEVEL'),
               'incorrect worker environment')
    log = (folder/'server.log').read_text(errors='replace')
    ensure('ERROR ' not in log and 'Traceback (most recent call last)' not in log, 'inspect server errors')
    ensure(log.count('4 denoiser forwards')>=4, 'Turbo4 LoRA not confirmed')
    samples = re.split(r'Video sampling params: steps=', log)[1:]
    ensure(len(samples)==5, f'{variant} expected 5 server requests')
    series = telemetry.read(folder/'telemetry.csv')
    host = []
    rows = []
    order = SHOTS[:2] + (SCENES[::-1] if variant in ('B-default','A-LOC') else SCENES)
    for i,(name,block) in enumerate(zip(order,samples),1):
        path = folder/name
        req = load(path/'request.json')
        t = load(path/'timing.json')
        job = load(path/'job.json')
        ensure(req==load(reference/name/'request.json'), f'unpaired {path}')
        image = folder.parent/'inputs'/Path(req['image']).name
        ensure(req['sha256']==hashlib.sha256(image.read_bytes()).hexdigest(), f'input {name}')
        ensure(t['seq']==i and t['warmup']==(i<=2) and t['shot']==name and t['variant']==variant, path)
        ensure(str(t['seed'])==req['fields']['seed'] and block.startswith('4 ') and
               f"seed={t['seed']}" in block.splitlines()[0],f'seed {path}')
        ensure(t['job']==job['id'] and job['status']=='completed' and job['num_frames']==124 and job['fps']==24, path)
        ensure(job['prompt']==req['fields']['prompt'] and job['model']==req['fields']['model'],path)
        ensure('4/4 [' in block and f"[OmniTiming] req={t['job']}" in block and
               'frames=124 frame_shape=(768, 1344, 3)' in block and 'audio_present=True' in block, 'log '+str(path))
        stage = job['stage_durations']
        ensure(abs(t['engine_s']-stage['stage_0_gen_ms']/1000)<0.1 and
               abs(t['api_s'] - t['end_epoch']+t['start_epoch'])<.01, 'time mismatch')
        ensure(t['api_s'] >= job['inference_time_s'] >= t['engine_s'] and t['encode_s']>0, path)
        with (path/'h3.mp4').open('rb') as f:
            ensure(hashlib.file_digest(f,'sha256').hexdigest()==t['sha256'], 'changed output')
        cards, summary = telemetry.summarize(series,t)
        for gpu,record in cards.items():
            host.append(dict(variant=variant,shot=name,seq=i,gpu=gpu,**record))
        rows.append(dict(variant=variant,shot=name,seq=i,warmup=i<=2,seed=t['seed'],
                         api_s=t['api_s'],engine_s=t['engine_s'],encode_s=t['encode_s'],
                         server_s=round(job['inference_time_s'],5),
                         queue_ms=round(stage['queue_wait_ms'],4),server_peak_mb=job['peak_memory_mb'],
                         **summary,job=t['job'],sha256=t['sha256']))
    return rows,host


def compare(rows):
    by_key = {(r['variant'],r['shot']):r for r in rows}
    results=[]
    for base,test in COMPARISONS:
        if (base,'bowl') not in by_key or (test,'bowl') not in by_key:
            continue
        for shot in SCENES:
            a,b = by_key[base,shot],by_key[test,shot]
            result = dict(base=base,test=test,shot=shot)
            for key in ('engine_s','api_s','gpu_wh'):
                result[key+'_saved'] = round(a[key]-b[key],4)
                result[key+'_saved_pct'] = round((1-b[key]/a[key])*100,3)
            results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--partial',action='store_true',help='inspect completed groups without updating the report')
    args = parser.parse_args()
    root = args.root.resolve()
    plan = load(root/'plan.json')
    ensure(plan['warmups']==2 and plan['measured']==3,'not a timing run')
    ref = root/plan['variants'][0]
    cmd = load(ref/'config.json')['cmd']
    records, device_rows, summaries = [], [], []
    for name in plan['variants']:
        path = root/name
        if args.partial and len(list(path.glob('*/timing.json'))) < 5:
            continue
        rows, host = inspect(path,cmd,ref)
        records.extend(rows)
        device_rows.extend(host)
        formal = rows[2:]
        data = dict(variant=name, ready_s=load(path/'config.json')['ready_s'], first_s=rows[0]['api_s'],
                    warm2_s=rows[1]['api_s'])
        for metric in ('api_s','engine_s','encode_s','gpu_wh','avg_util_pct'):
            data[metric] = median(r[metric] for r in formal)
        data['peak_mib'] = max(r['peak_mib'] for r in formal)
        data['max_c'] = max(r['max_c'] for r in formal)
        data['busy_samples'] = sum(r['busy_samples'] for r in formal)
        data['gen5x16_busy'] = sum(r['gen5x16_busy'] for r in formal)
        data['three_api_s'] = round(sum(r['api_s'] for r in formal),4)
        data['clips_per_hour'] = round(10800/data['three_api_s'],2)
        summaries.append(data)
        print(data)
    pairs = compare(records)
    if not args.partial:
        ensure(len({r['job'] for r in records})==len(records), 'duplicated jobs')
        export(root,'samples', records)
        export(root,'devices',device_rows)
        export(root,'summary',summaries)
        if pairs:
            export(root,'pairs',pairs)
        obj = dict(summary=summaries, paired=pairs, samples=records)
        (root/'summary.json').write_text(json.dumps(obj,indent=2,allow_nan=False))


if __name__=='__main__':
    os.umask(0o077)
    main()
