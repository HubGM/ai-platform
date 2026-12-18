"""Export the E7/E8 four-chunk GPU traces as one self-contained offline report."""
import argparse
import csv
from decimal import Decimal
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if __name__ == '__main__':
    sys.path.insert(0, str(HERE))
import tp_profile

RUNS = {0:'111914', 24:'111957', 49:'112043'}
METHODS = {'native':2, 'serial4':8, 'single4':5, 'dual4':8}


def intervals(events, rank, method):
    """Keep only integer nanoseconds relative to this capture's first kernel."""
    kernels = [e for e in events if e.get('cat')=='kernel' and e.get('ph')=='X']
    row = tp_profile.summarize(kernels,rank,method)
    if row['nccl_kernels'] != METHODS[method] or row['allreduce_kernels'] != METHODS[method]:
        raise ValueError('unexpected collective count')
    kernels = sorted((e for e in kernels if e['dur']>0),key=lambda e:e['ts'])
    start = kernels[0]['ts']
    tracks = [[],[],[]]
    for e in kernels:
        symbol = e['name']
        lane = 0 if symbol.lower().startswith('nccl') else 1 if tp_profile._gemm(symbol) else 2
        offset, width = round((e['ts']-start)*1000), round(e['dur']*1000)
        if not (0 < width <= offset+width < 1_000_000_000):
            raise ValueError('invalid relative kernel interval')
        tracks[lane].append([offset,width])
    return dict(lanes=tracks,shared=row['gemm_shared_ms'],pct=row['gemm_overlap_pct'])


def metrics(summary, trials, name):
    seq = sorted((r for r in trials if r['name']==name),key=lambda x:int(x['iteration']))
    if [int(r['iteration']) for r in seq] != list(range(1,27)):
        raise ValueError('expected 26 trials per method')
    values = []
    for r in seq:
        times = [float(r[f'rank{i}_ms']) for i in range(4)]
        if not all(math.isfinite(t) and t>0 for t in times) or max(times)!=float(r['slowest_ms']):
            raise ValueError('invalid rank times')
        values.append(max(times))
    ms = float(summary['median_ms'])
    if not math.isclose(median(values),ms,abs_tol=1e-6) or summary['bitwise'] not in ('True','False'):
        raise ValueError('invalid summary')
    return dict(ms=ms,exact=summary['bitwise']=='True')


def collect(folder, layer):
    plan = json.loads((folder/'plan.json').read_text())
    if (plan['layer']!=layer or plan['iters']!=26 or plan['layer_tokens']!=19904
            or plan['tp_ranks']!=[[0,1],[2,3]] or plan['dtype']!='bfloat16'):
        raise ValueError('unexpected layer benchmark')
    with (folder/'summary.csv').open() as f:
        summary = {r['name']:r for r in csv.DictReader(f)}
    with (folder/'trials.csv').open() as f:
        trials = list(csv.DictReader(f))
    table = {}
    for name in METHODS:
        result = metrics(summary[name],trials,name)
        result['ranks'] = []
        for rank in range(4):
            path = folder/'traces'/f'{name}-rank{rank}.json'
            events = json.loads(path.read_text(),parse_float=Decimal)['traceEvents']
            result['ranks'].append(intervals(events,rank,name))
        if min(r['shared'] for r in result['ranks']) != float(summary[name]['min_gemm_nccl_ms']):
            raise ValueError('trace and summary differ')
        table[name] = result
    return table


def build(root, folders=None):
    if folders is None:
        folders = [root/f'tp-20261218T{stamp}Z' for stamp in RUNS.values()]
    data = {layer:collect(folder,layer) for layer,folder in zip(RUNS,folders,strict=True)}
    payload = json.dumps(data,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    return TEMPLATE.replace('<!--measurements-->',payload)


TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>H3 · 通信与计算重叠实验</title>
<style>
*{box-sizing:border-box}
:root{--ink:#142739;--sub:#4a6071;--line:#dce3e9;--accent:#006858;--n:#b55a13;--g:#235fc7;--o:#687989}
body{margin:0;background:#f3f6f8;color:var(--ink);font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1120px;margin:0 auto;padding:32px 24px}
header,.row,.controls,.legend,.label{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.row,.label{justify-content:space-between}
small,p,footer{font-size:13px;color:var(--sub);margin:0}
.eyebrow{color:var(--accent);font-size:12px;font-weight:750;letter-spacing:.14em}
h1,h2{margin:4px 0;font-size:clamp(24px,3vw,32px);letter-spacing:-.015em}
h2{font-size:18px}
section{background:white;border:1px solid var(--line);margin-top:18px;padding:18px 24px;border-radius:12px}
.controls{gap:8px;color:var(--sub);font-size:13px}
.toggle{display:inline-flex;gap:2px;border:1px solid var(--line);border-radius:8px;padding:3px;background:white}
button{font:inherit;min-width:38px;background:white;border:0;border-radius:5px;color:var(--ink);padding:6px 12px;cursor:pointer}
button:hover{background:#eaf2f5}
button[aria-pressed=true]{background:var(--ink);color:white}
button:focus-visible{outline:3px solid var(--g)}
#finding{color:var(--accent);font-size:16px;font-weight:650}
table{border-collapse:collapse;width:100%;margin-top:10px;font-size:14px}
td,th{text-align:right;padding:7px 0 7px 10px;border-bottom:1px solid #e9eef1;white-space:nowrap}
th{font-weight:500;font-size:12px;color:var(--sub)}
td:first-child,th:first-child{text-align:left;padding-left:0;width:20%}
tbody tr:last-child td{border-bottom:0;color:var(--accent);font-weight:700}
.bar{width:35%}
.bar div{background:#e1e9ef;border-radius:2px}
.bar i{display:block;height:9px;background:#8599ae;border-radius:2px}
tr:last-child .bar i{background:#008473}
.legend{font-size:12px;color:var(--sub);margin:14px 0 6px;gap:16px}
.mark{display:inline-block;height:10px;width:12px;border-radius:2px;margin-right:5px}
.n{background:var(--n)}.g{background:var(--g)}.o{background:var(--o)}.inter{background:#c4ece1}
.label{margin:13px 0 4px;font-size:13px;gap:6px}
.label span{color:var(--accent);font-weight:600;font-size:12px}
.ruler,.grid{position:relative}
.ruler{height:18px;margin:0 1px;border-bottom:1px solid var(--line);font-size:11px;color:var(--sub)}
.ruler span{position:absolute;white-space:nowrap;top:0;transform:translateX(-50%)}
.ruler span:first-child{transform:none}
.ruler span:last-child{transform:translateX(-100%)}
.grid{background:#f4f7fa;cursor:crosshair;height:47px}
.grid i,.grid em,.grid b,.grid u{position:absolute;top:0;bottom:0}
.grid i{border-left:1px solid #d5dee6}
.grid b{height:12px;border-radius:1.5px;min-width:1px;box-shadow:inset -1px 0 #ffffff47}
.grid u{border-left:1px dashed #1b2939;display:none;pointer-events:none}
#reading{margin-top:12px;background:#f4f7fa;border-radius:5px;padding:7px 10px;font-size:12px;color:var(--sub)}
footer{margin:16px 3px 0}
@media(max-width:680px){
 main{padding:16px 10px} section{padding:13px 12px} table{font-size:12px}
 .bar{display:none} .label{margin-top:16px} .legend{gap:9px}
 th,td{padding-left:5px} button{min-width:34px;padding:6px 9px}
}
</style>
</head>
<body>
<main>
<header>
<div><div class="eyebrow">H3　/　E7 + E8</div>
<h1>单层通信与计算重叠</h1>
<p>四卡 · 两组 TP2 · BF16 · 每卡 19,904 行 · 真实权重与 LoRA，合成激活</p></div>
<div class="controls">DiT 层<div id="layers" class="toggle" role="group" aria-label="选择 DiT 层"></div></div>
</header>
<noscript>请在浏览器中启用 JavaScript 查看本地交互报告。</noscript>
<section>
<div class="row"><h2>单层基准计时</h2><div id="finding" aria-live="polite"></div></div>
<p>每轮取四卡中的最大耗时，再取 26 轮中位数。节省量为原生中位数减去对应方案中位数。</p>
<table><thead><tr><th>调度方案</th><th class="bar"></th><th>耗时 (ms)</th><th>节省 (ms)</th><th>逐位一致</th></tr></thead><tbody id="metrics"></tbody></table>
</section>
<section>
<div class="row"><h2>GPU 内核时间线</h2>
<div class="controls">Rank<div id="ranks" class="toggle" role="group" aria-label="选择逻辑 rank"></div></div></div>
<p>每个方案独立采集一次，以首个内核起点对齐。时间线仅用于观察重叠，性能比较以上方多轮计时为准。</p>
<div class="legend">
<span><i class="mark n"></i>NCCL</span><span><i class="mark g"></i>GEMM</span>
<span><i class="mark o"></i>其他内核</span><span><i class="mark inter"></i>NCCL 与 GEMM 交集</span>
</div>
<div id="axis" class="ruler"></div><div id="plots"></div>
<div id="reading"></div>
</section>
<footer>测量区间从注意力输出投影后的归约开始，到 FFN 输出归约及拼接完成。单侧方案仅将后一次归约与计算重叠，双侧方案同时处理前后两次。每个分块有 4,976 行。重叠比例以该次采样中 NCCL 内核运行区间的并集时长为分母。</footer>
</main>
<script type="application/json" id="data"><!--measurements--></script>
<script>
'use strict';
const el=id=>document.getElementById(id), data=JSON.parse(el('data').textContent);
const labels={native:'原生串行',serial4:'双侧分块串行',single4:'单侧重叠',dual4:'双侧重叠'};
const methods=Object.keys(labels), lanes=['NCCL','GEMM','其他内核'];
const hint='移动指针或轻触色块，查看该内核的相对起止时间。';
let layer=0, rank=0;
function controls(id, options, select){
 const group=el(id);
 for(const value of options){
  const b=document.createElement('button');
  b.textContent=value;
  b.setAttribute('aria-pressed',value===0);
  b.onclick=()=>{
   for(const s of group.children) s.setAttribute('aria-pressed',s===b);
   select(value);draw();
  };
  group.appendChild(b);
 }
}
function draw(){
 const table=data[layer], base=table.native.ms, save=base-table.dual4.ms;
 el('finding').textContent='第 '+layer+' 层 · 双侧重叠耗时降低 '+(100*save/base).toFixed(1)+'%';
 el('metrics').innerHTML=methods.map(k=>{
  const m=table[k];
  return '<tr><td>'+labels[k]+'</td><td class="bar"><div><i style="width:'+100*m.ms/base+'%"></i></div></td>'+
    '<td>'+m.ms.toFixed(2)+'</td><td>'+(k==='native'?'—':(base-m.ms).toFixed(2))+'</td><td>'+(m.exact?'是':'否')+'</td></tr>';
 }).join('');
 const rows=methods.map(k=>table[k].ranks[rank]);
 const end=Math.max(...rows.flatMap(r=>r.lanes.flat().map(([a,d])=>a+d)));
 const limit=Math.ceil(end/10000000)*10000000;
 const pos=ns=>100*ns/limit+'%';
 const ticks=Array.from({length:limit/10000000+1},(_,i)=>i*10000000);
 el('axis').innerHTML=ticks.map(x=>'<span style="left:'+pos(x)+'">'+x/1e6+(x===limit?' ms':'')+'</span>').join('');
 el('plots').innerHTML=rows.map((r,i)=>{
  const grid=ticks.map(x=>'<i style="left:'+pos(x)+'"></i>').join('');
  let shade='',bars='';
  for(const [a,d] of r.lanes[0]) for(const [b,w] of r.lanes[1]){
   const lo=Math.max(a,b), hi=Math.min(a+d,b+w);
   if(hi>lo) shade+='<em class="inter" style="left:'+pos(lo)+';width:'+pos(hi-lo)+'"></em>';
  }
  r.lanes.forEach((lane,j)=>lane.forEach(([a,d],k)=>{
   const info=labels[methods[i]]+' · '+lanes[j]+' #'+(k+1)+'　'+(a/1e6).toFixed(4)+' – '+((a+d)/1e6).toFixed(4)+' ms　耗时 '+(d/1000).toFixed(2)+' μs';
   bars+='<b class="'+'ngo'[j]+'" data-info="'+info+'" style="left:'+pos(a)+';width:'+pos(d)+';top:'+(2+j*15)+'px"></b>';
  }));
  return '<div class="label"><strong>'+labels[methods[i]]+'</strong><span>重叠 '+r.shared.toFixed(2)+' ms · '+r.pct.toFixed(1)+'%</span></div>'+
   '<div class="grid">'+grid+shade+bars+'<u></u></div>';
 }).join('');
 el('reading').textContent=hint;
}
function inspect(e){
 const grid=e.target.closest('.grid');
 if(!grid) return;
 const bounds=grid.getBoundingClientRect(), left=100*(e.clientX-bounds.left)/bounds.width+'%';
 for(const line of el('plots').querySelectorAll('u')){line.style.left=left;line.style.display='block'}
 el('reading').textContent=e.target.dataset.info||hint;
}
el('plots').onpointermove=inspect;
el('plots').onpointerdown=inspect;
el('plots').onpointerleave=e=>{
 if(e.pointerType==='touch') return;
 for(const line of el('plots').querySelectorAll('u'))line.style.display='none';
 el('reading').textContent=hint;
};
controls('layers',[0,24,49],n=>layer=n);
controls('ranks',[0,1,2,3],n=>rank=n);
draw();
</script>
</body></html>
'''


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,default=ROOT/'docs/h3/E78-timeline.html')
    cli.add_argument('--folders',type=Path,nargs=3,help='new runs for layers 0, 24, 49 in order')
    args = cli.parse_args()
    args.output.write_text(build(ROOT/'outputs/h3/experiments',args.folders),encoding='utf-8')
