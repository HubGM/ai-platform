from verify import *
out=root/'outputs/h3/experiments/fasth3-20261214'
out.mkdir(exist_ok=True)
names=['base-cold','base-warm','fast-cold','fast-warm','fast-repeat']
records={k:read(log/k/'checks.json') for k in names}
assert all(r['raw']['video']==records['base-warm']['raw']['video'] for r in records.values())
assert [x['started_backend'] for x in records.values()]==[True,False,True,False,False]
assert len(set(records[x]['pid'] for x in names if x.startswith('fast')))==1
assert 'FastH3 adapter active' in (log/'fast-cold/engine.log').read_text()
def mean(names):
    return {k:round(statistics.mean(records[n][k] for n in names),3) for k in ['workflow_s','engine_s']}
bc,bw,fc,fw=[mean(ns) for ns in (names[:1],names[1:2],names[2:3],names[3:])]
warm=bw['workflow_s']/fw['workflow_s']
cold=bc['workflow_s']/fc['workflow_s']
print(bc,bw,fc,fw,warm,cold)
(out/'timing.json').write_text(json.dumps(dict(baseline_warm=bw,fast_warm=fw,cold_speedup=cold,warm_speedup=warm,records=records),indent=2))
table=['run,steps,workflow_seconds,engine_seconds,raw_lufs,preview_lufs,output']
for k,v in records.items():
    table.append(f"{k},{v['steps']},{v['workflow_s']},{v['engine_s']},{v['raw']['lufs']},{v['preview']['lufs']},{v['output']}")
(out/'runs.csv').write_text('\n'.join(table)+'\n')
cards=[]
for name,title,c,w in [('base-warm','H3 · 50 步',bc,bw),('fast-warm','FastH3 · 4 步',fc,fw)]:
    r=records[name]
    f=root/r['output']/'h3-vscode.mp4'
    cards.append(f"""<article><header><h2>{title}</h2><strong>{w['workflow_s']:.1f} 秒</strong></header>
    <video muted preload="auto" playsinline src="data:video/mp4;base64,{base64.b64encode(f.read_bytes()).decode()}"></video>
    <section><div><button class="audio">试听</button><a download="{name}.mp4">下载预览 ↓</a></div>
    <dl><dt>首次加载并生成</dt><dd>{c['workflow_s']:.1f} 秒</dd><dt>已加载时的引擎耗时</dt><dd>{w['engine_s']:.1f} 秒</dd>
    <dt>本条原片响度</dt><dd>{r['raw']['lufs']} LUFS</dd></dl></section></article>""")
prompt=read(root/'workspace/comfy/01-api.json')['prompt']['3']['inputs']['prompt']
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>风铃 · FastH3 对照</title><style>
*{box-sizing:border-box}body{margin:0;background:#121719;color:#f5f4ed;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1280px;padding:36px 4vw;margin:auto}header,section div,nav{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:9px}
h1,h2{margin:0;font-weight:600}h1{font-size:clamp(25px,3vw,40px)}h2{font-size:19px}strong{color:#ffda88;font-size:21px}small{color:#9ed2d2;letter-spacing:.13em}
p,dt,footer{color:#bfccce}article{overflow:hidden;border:1px solid #3d4749;background:#1e2829;border-radius:12px}article header,section{padding:13px 19px}
video{width:100%;aspect-ratio:7/4;display:block;background:#111;cursor:pointer}button,a{font:inherit;color:inherit;cursor:pointer}button{border-radius:7px;padding:7px 15px;background:#2b3a3c;border:1px solid #637574}a{text-decoration:none;color:#ffda88}button[aria-pressed=true],#play{background:#ffda88;color:#172323;border-color:#ffda88}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}dl{display:grid;grid-template-columns:1fr auto;margin-bottom:4px;gap:5px}dd{margin:0;text-align:right}
nav{padding:18px 0;border-bottom:1px solid #374747}input{flex:1;accent-color:#ffda88;min-width:90px}footer{font-size:13px}summary{cursor:pointer}
@media(max-width:700px){.grid{grid-template-columns:1fr}nav{position:sticky;bottom:0;background:#121719}main{padding:20px 4vw}}
</style><main><small>MINIMAX H3　/　四卡 BF16　·　同种子文生视频</small>
<header><h1>风铃 · 四步与五十步</h1><strong>已加载时加速 SPEED×</strong></header>
<p>对比玻璃轮廓、纸签摆动和铃声。选择一侧试听，也可以暂停后逐帧比较。点击画面全屏。</p>
<div class="grid">CARDS</div>
<nav><button id="play">同步播放</button><input type="range" id="range" min="0" max="123" value="0" aria-label="对齐两段视频"><output></output><button id="prev">−1 帧</button><button id="next">+1 帧</button></nav>
<p>1344 × 768　/　24 fps　/　124 帧　/　种子 1209</p>
<details><summary>查看完整提示词</summary><p>PROMPT</p></details><footer>同一风铃提示词。原生 H3 热运行 1 次，FastH3 热运行 2 次取均值。首次加载各测 1 次。视频为响度调整后的有声预览。两版构图和动作可能不同。</footer></main>
<script>
const v=[...document.querySelectorAll('video')],b=[...document.querySelectorAll('.audio')],q=document.querySelector('#range'),p=document.querySelector('#play');
let active=false,token=0;
function listen(i){v.forEach((f,k)=>{f.muted=k!==i;b[k].ariaPressed=String(!f.muted);b[k].textContent=f.muted?'切换到这版声音':'已选音轨'})}
function pause(){active=false;token++;v.forEach(f=>f.pause());p.textContent='同步播放'}
function mark(n){q.value=n;document.querySelector('output').value=(n/24).toFixed(2)+' s · '+(n+1)+'/124'}
function seek(n){pause();let a=Math.max(0,Math.min(123,n));mark(a);v.forEach(f=>f.currentTime=a/24+.001)}
p.onclick=async()=>{if(active){pause();return}if(+q.value>=123)seek(0);active=true;let id=++token;p.textContent='暂停';await Promise.all(v.map(f=>f.play()));
function tick(){if(id!==token)return;mark(Math.min(123,Math.floor(v[0].currentTime*24)));if(v[0].ended){pause();return}
if(!v[1].seeking&&Math.abs(v[1].currentTime-v[0].currentTime)>.1)v[1].currentTime=v[0].currentTime;requestAnimationFrame(tick)}tick()};
v.forEach((f,i)=>{f.onclick=()=>f.requestFullscreen?.();b[i].onclick=()=>listen(i);document.querySelectorAll('a')[i].href=f.src})
q.oninput=()=>seek(+q.value);document.querySelector('#prev').onclick=()=>seek(+q.value-1);document.querySelector('#next').onclick=()=>seek(+q.value+1);listen(1);mark(0)
</script></html>"""
(out/'compare.html').write_text(page.replace('SPEED',f'{warm:.2f}').replace('PROMPT',html.escape(prompt)).replace('CARDS',''.join(cards)))
