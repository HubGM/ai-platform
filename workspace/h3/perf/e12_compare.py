"""Verify matched same-instance E12 controls, plus two counterbalanced launches."""
import argparse
import hashlib
import os
from pathlib import Path
from math import isfinite
from statistics import mean
import sys

def sp_policy(report, key):
    """Permit an explicit research service opt-in only after two successful launches."""
    rows = report['rows']
    ensure(report['key']==key and report['transport']=='ce' and len(rows)==8 and verify(rows),
           'incompatible or non-exact CE replay')
    first = rows[0]['first']
    ensure(first in e12_run.e12_bench.SPLITS and all(r['first']==first and
           r['warmup']==(r['shot']=='warm1') and r['valid'] in e12_run.VALID for r in rows)
           and {(r['shot'],r['order']) for r in rows}=={
               (s,o) for s in ('warm1', *e12_run.SHOTS) for o in e12_run.ORDERS},
           'incomplete counterbalanced CE replay')
    for name in ('e12_sp.py','e12_ce.py','e12_overlay.py'):
        ensure(hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
               ==report['hashes'][name], 'changed SP source')
    ensure(all({r['valid'] for r in rows if r['order']==order and not r['warmup']}
               ==set(e12_run.VALID) for order in e12_run.ORDERS),
           'both valid lengths must have a formal replay in each order')
    ensure(all(isfinite(r[mode+'_'+metric]) and r[mode+'_'+metric] > 0
               for r in rows for mode in ('native','serial','overlap')
               for metric in ('api_s','stage_s')), 'invalid replay timing')
    metrics = totals(rows)
    ensure(metrics[0]['overlap']<=31.46, 'mean replay latency exceeds E12 target')
    for metric in metrics[:2]:
        ensure(metric['saved_vs_native_pct']>=2 and metric['saved_vs_serial_pct']>0,
               'insufficient benefit for service opt-in')
    return dict(first=first,transport='ce',valid=list(e12_run.VALID))


if __name__=='__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import client
import e9_compare as e9
import e10_compare
import e11_compare
import e12_run
from report import ensure, load
import run
import telemetry


def analyze(root, bench, replay):
    import e12_overlay
    header = load(root/'plan.json')
    first,order = header['first'],header['order']
    offset = e12_run.OFFSETS[e12_run.ORDERS.index(order)]
    folder = root/'A-heads'
    specs = e12_run.plan(first,order)
    identity = e11_compare.provenance(root)
    ensure(e12_run.qualify(bench,identity['key'])==first and header['seed_offset']==offset
           and header['e9']=={'A-heads':specs} and header['bench']==bench.name
           and load(folder/'heads.json')==[s['sp'] for s in specs], 'plan or qualified candidate changed')
    ensure(header['transport']==load(bench/'plan.json')['transport']==load(folder/'transport.json'),
           'transport mismatch')
    cfg,ranks,blocks,source = e9.launch(folder,specs)
    policy = load(folder/'policy.json')
    pids = [w['pid'] for w in ranks['workers']]
    inputs = {s:(hashlib.sha256(image).hexdigest(), prompt, str(seed+offset))
              for s,_,image,prompt,seed in client.replay(replay)}
    series = telemetry.read(folder/'telemetry.csv',ranks['order'])
    end = cfg['ready_epoch']
    jobs, data = set(), {}
    for seq,(spec,log) in enumerate(zip(specs,blocks,strict=True),1):
        shot,sp = spec['shot'],spec['sp']
        path = folder/spec['name']
        timing,req,frames,stage,samples = e9.check_request(path,spec,seq,log,cfg['cmd'],end)
        ensure(timing['job'] not in jobs, 'duplicate ID')
        jobs.add(timing['job'])
        end = timing['end_epoch']
        ensure(inputs[shot]==(req['sha256'],req['fields']['prompt'],req['fields']['seed']), 'new input')
        decision = e11_compare.decision(log,pids,seq,spec,policy)
        ensure(decision['chunks']==4 and decision['reuse'], 'changed TP strategy')
        valid = e12_overlay.receipts(log,pids,sp,seq)
        _, metrics = telemetry.summarize(series,timing)
        mp4 = path/'h3.mp4'
        media = e10_compare.media_check(mp4,spec,timing,frames,samples)
        data.setdefault(shot,{})[sp] = dict(path=mp4,req=req,media=media,seq=seq,valid=valid,
                api_s=timing['api_s'], stage_s=round(stage,7), **metrics)
    result = []
    for shot, group in data.items():
        a,b,c = (group[m] for m in ('native',f'serial_{first}',f'overlap_{first}'))
        ensure(a['req']==b['req']==c['req'] and a['valid']==b['valid']==c['valid'], 'unmatched input')
        row = dict(order=order, shot=shot, warmup=shot.startswith('warm'), first=first, valid=a['valid'])
        for name,record in zip(('native','serial','overlap'),(a,b,c),strict=True):
            for k in ('seq','api_s','stage_s','gpu_wh','peak_mib','max_c'):
                row[name+'_'+k] = record[k]
            if name!='native':
                row.update({name+'_'+k:v for k,v in e11_compare.compare_media(a,record).items()})
        result.append(row)
    sources = load(root/'versions.json')['scripts_sha256']
    hashes = {k:sources[k] for k in ('e12_sp.py','e12_ce.py','e12_overlay.py')}
    for name, digest in hashes.items():
        ensure(hashlib.sha256((root/'scripts'/name).read_bytes()).hexdigest()==digest
               and hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()==digest,
               'SP source differs from run')
    return dict(key=identity['key'],cmd=cfg['cmd'],rows=result,source=source,hashes=hashes,
                transport=header['transport'],
                start=cfg['start_epoch'],end=end,policy=policy)


def totals(rows):
    hot = [r for r in rows if not r['warmup']]
    ensure(hot, 'no formal requests')
    result = []
    for metric in ('api_s','stage_s','gpu_wh'):
        a,b,c = [mean(r[mode+'_'+metric] for r in hot) for mode in ('native','serial','overlap')]
        result.append(dict(metric=metric, n=len(hot), native=a,serial=b,overlap=c,
                           saved_vs_native_pct=100*(1-c/a),saved_vs_serial_pct=100*(1-c/b),
                           wins=sum(r['overlap_'+metric]<r['native_'+metric] for r in hot)))
    return result


def verify(rows):
    return all(r[mode+'_'+key] for r in rows for mode in ('serial','overlap')
               for key in ('video_equal','file_equal','audio_equal')) and all(
        r[mode+'_ssim_min']==1 and r[mode+'_ssim_frames']==124 for r in rows for mode in ('serial','overlap'))


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots',type=Path,nargs='+')
    parser.add_argument('--replay',type=Path,required=True)
    parser.add_argument('--bench',type=Path,required=True)
    args=parser.parse_args()
    ensure(1<=len(args.roots)<=2,'expected one or two trials')
    reports=[analyze(r,args.bench,args.replay) for r in args.roots]
    dest=args.roots[-1]
    if len(reports)==2:
        a,b=reports
        ensure([r['rows'][0]['order'] for r in reports]==list(e12_run.ORDERS)
               and a['end']<=b['start'] and all(a[k]==b[k] for k in ('cmd','policy','key','hashes','transport')),
               'expected matched forward/reverse runs')
    rows=[row for r in reports for row in r['rows']]
    (dest/'e12-pairs.csv').write_text(e9.table(rows))
    (dest/'e12-summary.csv').write_text(e9.table(totals(rows)))
    print(e9.table(totals(rows)))
    ensure(verify(rows),'media mismatch, retain E11')
    print('verified',len(rows)*2,'MP4 pairs')
    if len(reports)==2:
        report = dict(rows=rows,**{k:a[k] for k in ('key','hashes','transport')})
        if report['transport']=='ce':
            print('approved by replay checks',sp_policy(report,a['key']))
        run.write(dest/'e12-verified.json',report)
