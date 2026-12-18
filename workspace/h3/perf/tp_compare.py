"""Revalidate E7/E8 media, stage times and per-rank receipts. Optional opposite-order repeat."""
import argparse
import json
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import gallery
import protocol_repeat as repeat
import qk_compare
from report import SHOTS, ensure, load


def session(root):
    result = qk_compare.analyze(root, tp=True)
    table = qk_compare.public_csv(result)
    (root/'tp.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (root/'tp.csv').write_text(table,newline='')
    gallery.build_protocol(root,tp=True)
    print(root.name, result['totals'], result['file_equal'], flush=True)
    first,last = result['launch_order']
    versions = load(root/'versions.json')
    context = dict(
        sources={k:v['source_sha256'] for k,v in result['summary'].items()},
        cmd=load(root/first/'config.json')['cmd'],
        cards=[(w['index'],w['uuid'],w['pci_bus_id']) for w in load(root/first/'rank.json')['workers']],
        adapter=repeat.digest(root/'inputs/FrameTurbo4.verified.json'),
        model=versions['model_revision'], packages=versions['packages'])
    result['override'] = {}
    return dict(report=result,context=context,start=load(root/first/'config.json')['start_epoch'],
                end=max(result['samples'][last][shot]['end_epoch'] for shot in SHOTS))


def combine(first,second):
    result = repeat.combine(first,second)
    for row in result['paired']:
        report = (first,second)[row['round']-1]['report']
        source, = [r for r in report['paired'] if r['shot']==row['shot']]
        for key in ('stage0_ms_base','stage0_ms_test','stage0_ms_saved','outside_stage0_ms_saved'):
            row[key] = source[key]
    rows = result['paired']
    for sub,totals in [(rows,result['totals']),(rows[:3],result['rounds'][0]),(rows[3:],result['rounds'][1])]:
        a,b = (round(sum(row['stage0_ms_'+k] for row in sub),5) for k in ('base','test'))
        totals['stage0_ms'] = dict(base=a,test=b,saved=round(a-b,5),saved_pct=round(100*(1-b/a),3))
    result['all_mp4_equal'] = all(all(r['report']['file_equal'].values()) for r in (first,second))
    return result


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--first',type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.first:
        ensure(root != args.first.resolve(),'expected independent runs')
        data = combine(session(args.first.resolve()),session(root))
        (root/'tp-repeat.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        (root/'tp-repeat.csv').write_text(repeat.public_csv(data['paired']),newline='')
        print('combined',data['totals'],'all pairs identical',data['all_mp4_equal'])
    else:
        session(root)
