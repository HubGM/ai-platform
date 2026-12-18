"""Build the private, offline HTML companion from verified E1 or E2 results."""
import argparse
import base64
import hashlib
import html
import json
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from report import LABELS, SCENES, load, ensure


def add_clip(copies, sample, meta, path):
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    ensure(sha==meta['sha256']==sample['sha256'] and meta['ok'], path)
    copies.setdefault(sha,data)
    sample['rms'] = meta['audio']['rms_dbfs']


def build_protocol(root):
    result = load(root/'protocol.json')
    base, test = result['base'], result['test']
    ensure(result['ok'] and base=='A-default' and test!=base and
           set(result['launch_order'])=={base, test}, 'expected verified protocol results')
    order = '、'.join(result['order'].split(','))
    variable, = result['override'].items()
    stats = dict(version=root.name, labels=LABELS, choices=[test], summary=[], samples=[],
                 protocol=f"物理卡序 {order}。仅 {test} 设置 {'='.join(variable)}。"
                          f"启动顺序为 {' → '.join(result['launch_order'])}，第二组倒序生成三个镜头。")
    copies = {}
    for name in (base, test):
        rows = result['samples'][name]
        group = result['summary'][name]
        cfg = load(root/name/'config.json')
        ensure(name==cfg['variant'] and cfg['order']==result['order'], 'wrong launch config')
        stats['summary'].append(dict(group['medians'],variant=name,ready_s=cfg['ready_s'],
                                      first_s=rows['warm1']['api_s'],warm2_s=rows['warm2']['api_s'],
                                      three_api_s=group['totals']['api_s'],peak_mib=group['peak_mib'],
                                      max_c=group['max_c']))
        for shot in SCENES:
            r = rows[shot]
            ensure(r['variant']==name and r['shot']==shot and not r['warmup'], shot)
            # Omit job ids, physical device identities and internal file paths.
            sample = {k:r[k] for k in ('variant','shot','seed','sha256','engine_s','encode_s',
                                      'api_s','gpu_wh','peak_mib')}
            add_clip(copies,sample,r['media'],root/name/shot/'h3.mp4')
            if name==test:
                ref = result['samples'][base][shot]
                diff = r['media']['vs_default']
                ensure(diff['request_equal'] and diff['reference_sha256']==ref['sha256'] and
                       diff['ssim_frames']==124 and r['seed']==ref['seed'], shot)
                sample.update(ssim=diff['ssim_mean'],minimum=diff['ssim_min'],
                              frame=diff['ssim_min_frame'],audio_equal=diff['audio_equal'],
                              video_equal=diff['video_equal'])
            stats['samples'].append(sample)
    render(root,stats,copies,[('protocol','逐镜配对')])


def build(root, eager=None):
    quality = load(root/'quality.json')
    stats = load(root/'summary.json')
    ensure(quality['ok'] and not quality['pending'], 'finish quality checks first')
    variants = [s['variant'] for s in stats['summary']]
    ensure(variants[0]=='A-default' and len(variants)==4, 'full matrix only')
    stats['summary'].sort(key=lambda x:(x['variant'].endswith('LOC'),x['variant'][0]))
    copies = {}
    stats['samples'] = [s for s in stats['samples'] if not s['warmup']]
    for sample in stats['samples']:
        name,shot = sample['variant'],sample['shot']
        meta = quality['variants'][name][shot]
        path = root/name/shot/'h3.mp4'
        add_clip(copies,sample,meta,path)
        sample['ssim'] = meta.get('vs_default',{}).get('ssim_mean')
    stats['labels'] = LABELS
    stats['version'] = root.name
    stats['choices'] = [v for v in variants if v!='A-default']
    ensure(len(stats['samples'])==len(SCENES)*4,'missing shots')
    if eager:
        match = load(eager/'comparison.json')
        ensure(match['baseline']==root.name and match['test']==eager.name,'wrong reference')
        rows = load(eager/'summary.json')
        qa = load(eager/'quality.json')
        ensure(qa['ok'] and len(rows['summary'])==1,'unchecked eager run')
        stats['eager'] = dict(rows['summary'][0],variant='A-eager')
        stats['choices'].insert(0,'A-eager')
        for s in rows['samples']:
            if s['warmup']:
                continue
            shot = s['shot']
            ref = quality['variants']['A-default'][shot]
            diff = match['vs_default'][shot]
            ensure(diff['request_equal'] and diff['reference_sha256']==ref['sha256'],shot)
            add_clip(copies,s,qa['variants']['A-default'][shot],eager/'A-default'/shot/'h3.mp4')
            stats['samples'].append(dict(s,variant='A-eager',ssim=diff['ssim_mean']))
    render(root,stats,copies,[('samples','逐次请求'),('devices','逐卡遥测汇总'),
                              ('pairs','单变量配对'),('summary','分组汇总')],eager)


def render(root, stats, copies, tables, eager=None):
    tpl = Path(__file__).with_name('report.html').read_text()
    downloads = []
    for name,label in tables:
        b64 = base64.b64encode((root/(name+'.csv')).read_bytes()).decode()
        downloads.append(f'<a href="data:text/csv;base64,{b64}" download="{name}.csv">{html.escape(label)} ↓</a>')
    if eager:
        b64 = base64.b64encode((eager/'eager.csv').read_bytes()).decode()
        downloads.append(f'<a href="data:text/csv;base64,{b64}" download="eager.csv">关闭编译 ↓</a>')
    tpl = tpl.replace('<!--downloads-->', ' '.join(downloads))
    tpl = tpl.replace('<!--results-->',json.dumps(stats,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c'))
    head,tail = tpl.split('<!--streams-->')
    partial = root/'compare.part'
    with partial.open('w') as f:
        f.write(head)
        for sha,data in copies.items():
            f.write(f'<script type="application/octet-stream" id="clip-{sha}">')
            f.write(base64.b64encode(data).decode('ascii'))
            f.write('</script>\n')
        f.write(tail)
    partial.replace(root/'compare.html')


if __name__=='__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--eager',type=Path)
    mode.add_argument('--protocol',action='store_true',help='read paired protocol.json instead of E1')
    args = parser.parse_args()
    if args.protocol:
        build_protocol(args.root)
    else:
        build(args.root,args.eager)
