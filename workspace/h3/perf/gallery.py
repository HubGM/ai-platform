"""Build the private, offline HTML companion from verified, local E1 results."""
import argparse
import base64
import hashlib
import html
import json
import os
from pathlib import Path

from report import LABELS, SCENES, load, ensure


def build(root):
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
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        ensure(sha==meta['sha256']==sample['sha256'] and meta['ok'], path)
        copies.setdefault(sha,data)
        sample['ssim'] = meta.get('vs_default',{}).get('ssim_mean')
        sample['rms'] = meta['audio']['rms_dbfs']
    stats['labels'] = LABELS
    stats['version'] = root.name
    stats['choices'] = [v for v in variants if v!='A-default']
    ensure(len(stats['samples'])==len(SCENES)*4,'missing shots')
    tpl = Path(__file__).with_name('report.html').read_text()
    downloads = []
    for name,label in [('samples','逐次请求'),('devices','逐卡遥测汇总'),('pairs','单变量配对'),('summary','分组汇总')]:
        b64 = base64.b64encode((root/(name+'.csv')).read_bytes()).decode()
        downloads.append(f'<a href="data:text/csv;base64,{b64}" download="{name}.csv">{html.escape(label)} ↓</a>')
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
    build(parser.parse_args().root)
