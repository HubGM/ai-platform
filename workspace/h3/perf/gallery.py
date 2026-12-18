"""Build the private, offline HTML companion from verified H3 results."""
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


def build_protocol(root, compile_study=False, precision=False, qk=False, tp=False):
    if tp:
        stem,series = 'tp','E7 / E8'
    elif qk:
        stem,series = 'qk','E6'
    elif precision:
        stem,series = 'precision','E4'
    elif compile_study:
        stem,series = 'compile','E3'
    else:
        stem,series = 'protocol','E2'
    result = load(root/(stem+'.json'))
    base, test = result['base'], result['test']
    ensure(result['ok'] and base=='A-default' and test!=base and
           set(result['launch_order'])=={base, test}, 'expected verified protocol results')
    order = '、'.join(result['order'].split(','))
    if qk or tp:
        if tp:
            ensure(test in ('A-single4','A-dual4'), 'expected E7/E8 results')
            mode = '单侧' if test == 'A-single4' else '双侧'
            intro = f"{test} 将 19,904 行分为四块，使用{mode} AllReduce 与 FFN 流水线。"
        else:
            ensure(test=='A-qk', 'expected E6 results')
            intro = "A-qk 使用 Triton 融合 Q/K 归一化、旋转位置编码和发送打包。"
        totals = result['totals']
        change = (intro +
                  f"预热后三镜合计，基准减去融合组，模型阶段相差 {totals['stage0_ms']['saved']:+.1f} ms，"
                  f"完整请求相差 {totals['api_s']['saved']*1000:+.1f} ms。"
                  f"含预热共五对视频，{sum(result['file_equal'].values())} 对 MP4 逐字节一致。")
    elif precision:
        ensure(test=='A-fp8', 'expected E4 results')
        change = ('A-default 使用 BF16，A-fp8 对 Transformer 启用在线 FP8。'
                  'AdaLN 权重驻留位置也随配置变化。')
    elif compile_study:
        ensure(test=='A-guard', 'expected E3 guard results')
        a,b = [result['summary'][k] for k in (base,test)]
        change = (f"A-guard 仅在参考 KV 缓存启用时读取层号。四卡重编译上限警告次数"
                  f"从 {a['recompile_limit_hits']} 变为 {b['recompile_limit_hits']}。")
    else:
        variable, = result['override'].items()
        change = f"仅 {test} 设置 {'='.join(variable)}。"
    stats = dict(version=root.name, labels=LABELS, choices=[test], summary=[], samples=[],
                 cards=len(result['order'].split(',')), series=series,
                 protocol=f"物理卡序 {order}。{change}"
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
        if precision:
            stats['summary'][-1].update(to_first_s=group['launch_to_first_download_s'],
                                        to_fifth_s=group['launch_to_fifth_download_s'])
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
    tables = [(stem,'逐镜配对')]
    if precision:
        tables.append(('startup','启动与显存'))
    render(root,stats,copies,tables)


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
    count = stats.get('cards', 4)
    tpl = tpl.replace('{{cards}}', {2:'双卡', 4:'四卡'}[count]).replace('{{count}}', str(count))
    tpl = tpl.replace('{{precision}}', 'BF16 与在线 FP8' if stats.get('series') == 'E4' else 'BF16')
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
    mode.add_argument('--compile-study',action='store_true',help='read paired compile.json instead of E1')
    mode.add_argument('--precision',action='store_true',help='read paired precision.json instead of E1')
    mode.add_argument('--qk',action='store_true',help='read paired qk.json instead of E1')
    mode.add_argument('--tp',action='store_true',help='read paired TP results')
    args = parser.parse_args()
    if args.protocol or args.compile_study or args.precision or args.qk or args.tp:
        build_protocol(args.root,args.compile_study,args.precision,args.qk,args.tp)
    else:
        build(args.root,args.eager)
