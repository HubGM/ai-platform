"""Build an offline review with explicit, editable single-shot retake workflows."""
import base64
import csv
from html import escape
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FIELDS = ['外观','动作','机位']

def thumb(image):
    buf = io.BytesIO()
    image.save(buf,'JPEG',quality=91)
    return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()

def render(folder, info, ref, frames):
    lines = [info['report'], '成片 '+info['source']]
    cards = []
    csvrows = []
    graph = json.loads((ROOT/'workspace/comfy/37-api.json').read_text())['extra_data']['extra_pnginfo']['workflow']
    for row in info['rows']:
        num, result = row['index'],row['result']
        start = 5*(num-1)
        label = f'第 {num} 镜　{start:02}–{start+5:02} 秒'
        lines.append('\n'+label+'　'+' · '.join(k+result[k]['status'] for k in FIELDS))
        lines.append(result['动作']['evidence'])
        bad = any(result[k]['status']=='异常' for k in FIELDS)
        check = bad or any(result[k]['status']=='待核' for k in FIELDS)
        workflow = next(n for n in graph['nodes'] if n['id']==2)
        workflow['widgets_values'] = [info['report'],num,'',1]
        payload = base64.b64encode(json.dumps(graph,ensure_ascii=False).encode()).decode()
        images = frames[(num-1)*5:num*5]
        images[2].save(folder/f'still-{num:02}.jpg',quality=88)
        strip = ''.join(f'<button><img src="{thumb(im)}" alt="第{num}镜采样{j+1}"><span>{start+f/24:.2f} s</span></button>'
                        for j,(im,f) in enumerate(zip(images,info['sample_frames'])))
        details = ''
        for k in FIELDS:
            value, reason = result[k]['status'],result[k]['evidence']
            details += f'<div class="line"><b>{k}</b><strong class="{value}">{value}</strong><span>{escape(reason)}</span></div>'
            csvrows.append([num,start,start+5,k,value,reason])
        ratio = row.get('scale')
        scale = f"采样图匹配区域的尺度变化 {(ratio['ratio']-1)*100:+.1f}% · 可能来自运镜或主体移动" if ratio else '采样图特征匹配不足，未估计尺度'
        cards.append(f'''<article data-check="{int(check)}"><header><h2>{label}</h2>
<a download="H3-{info['report']}-{num:02}.json" href="data:application/json;base64,{payload}">下载本镜重拍工作流 ↓</a></header>
<p>{escape(row['goal'].splitlines()[-1])}</p><div class="strip">{strip}</div>{details}<p>{scale}</p>
<p class="hint">备选动作　{escape(result['建议'] or '请手动填写')}</p></article>''')
    lines.append('\n仅依据抽帧判断外观、动作及机位，声音请用 35 复核。')
    (folder/'summary.txt').write_text('\n'.join(lines))
    with (folder/'evidence.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow(['镜号','开始秒','结束秒','项目','判断','画面证据'])
        for r in csvrows:
            if r[-1].lstrip().startswith(('=','+','-','@')):
                r[-1]="'"+r[-1]
            writer.writerow(r)
    page = Path(__file__).with_name('page.html').read_text()
    for key,value in [('REF',thumb(ref)),('ID',info['report']),('SRC',info['source']),('COUNT',str(len(cards))),('CARDS',''.join(cards))]:
        page = page.replace('@@'+key+'@@',value)
    (folder/'review.html').write_text(page)
