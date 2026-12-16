"""Compare current A-default vs a matched eager run, with identical request data."""
import argparse
import os
from pathlib import Path
from statistics import median
import json

import quality
from report import load, ensure, export, SHOTS

GROUP = 'A-default'


def check(base, test):
    keys = ['order','policy']
    configs = [load(path/GROUP/'config.json') for path in (base,test)]
    a,b = configs
    ensure(b['cmd']==a['cmd']+['--enforce-eager'] and all(a[k]==b[k] for k in keys),'config mismatch')
    va,vb = (load(d/'versions.json') for d in (base,test))
    ensure(va['packages']==vb['packages'] and va['model_revision']==vb['model_revision'],'version drift')
    ensure((base/'inputs/FrameTurbo4.verified.json').read_bytes()==(test/'inputs/FrameTurbo4.verified.json').read_bytes(),'adapter drift')
    inputs = []
    for d in (base,test):
        ensure(load(d/'quality.json')['ok'],'run quality check first')
        inputs.append({s['shot']:s for s in load(d/'summary.json')['samples'] if s['variant']==GROUP})
    diffs, rows = {}, []
    for shot in SHOTS:
        baseline,candidate = (batch[shot] for batch in inputs)
        ensure(baseline['seq']==candidate['seq'], 'different request positions')
        a_media,b_media = (load(p/'quality.json')['variants'][GROUP][shot] for p in (base,test))
        ensure(b_media['request_sha256']==a_media['request_sha256'], 'different requests')
        if not baseline['warmup']:
            a_media['path'] = str(base/a_media['path'])
            quality.compare(test,b_media,a_media)
            ensure(b_media['ok'], b_media['issues'])
            diffs[shot] = b_media['vs_default']
        row = dict(shot=shot)
        for key in ('api_s','engine_s','gpu_wh','peak_mib'):
            before,after = baseline[key],candidate[key]
            row.update({key+'_ref':before,key+'_eager':after,key+'_saved':round(before-after,4),
                        key+'_saved_pct':round(100*(1-after/before),2)})
        rows.append(row)
    export(test,'eager',rows)
    report = dict(baseline=base.name,test=test.name,ready_s=[a['ready_s'],b['ready_s']],
                  clips=rows,vs_default=diffs,
                  hot_median_api_s=[median(t[key] for t in rows[2:]) for key in ('api_s_ref','api_s_eager')],
                  hot_median_engine_s=[median(t[key] for t in rows[2:]) for key in ('engine_s_ref','engine_s_eager')])
    (test/'comparison.json').write_text(json.dumps(report,indent=2))
    print({k:v for k,v in report.items() if k not in ('clips','vs_default')})
    for row in rows:
        print(row['shot'], row['api_s_ref'], row['api_s_eager'], diffs.get(row['shot'],{}).get('ssim_mean'))


if __name__=='__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('eager',type=Path)
    args = parser.parse_args()
    check(args.baseline.resolve(), args.eager.resolve())
