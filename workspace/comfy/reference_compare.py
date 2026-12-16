"""Bundle our two Ref2VA trials as a standalone local comparison page."""
from verify_references import waveform, np, root, here, json, Path, hashlib
import base64, html,sys,subprocess
def data(path,kind):
    return 'data:'+kind+';base64,'+base64.b64encode(path.read_bytes()).decode()
def energy(path,colour):
    w=waveform(path)
    a=np.sqrt((w[:len(w)//320*320].reshape(-1,320)**2).mean(axis=1))
    xy=' '.join(f'{i*4},{78-74*x/a.max():.2f}' for i,x in enumerate(a))
    return f'<svg viewBox="0 0 1040 80" preserveAspectRatio="none" aria-hidden="true"><polygon fill="{colour}" fill-opacity=".15" points="0,80 {xy} {4*(len(a)-1)},80"/><polyline fill="none" stroke="{colour}" stroke-width="2.5" points="{xy}"/></svg>'
style="""
*{box-sizing:border-box}
body{margin:0;background:#f6f5ef;color:#173834;font:16px/1.65 system-ui,'Microsoft Yahei',sans-serif}
main{max-width:1290px;margin:auto;padding:28px 4vw 52px}
header,nav,.meta,.bar{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{padding-bottom:18px;border-bottom:1px solid #c6d2cc}
h1{margin:3px 0 0;font-size:clamp(22px,3vw,34px);line-height:1.36;letter-spacing:.02em}
small,.meta{color:#4c6762;font-size:14px}header small{letter-spacing:.14em;font-weight:650;color:#146c63}
button{background:none;color:#1f544f;font:inherit;font-weight:600;cursor:pointer;border:1px solid #bdcec9;padding:8px 18px;border-radius:9px}
button[aria-pressed=true],.play{background:#125b50;border-color:#125b50;color:white}
button:hover{box-shadow:0 0 0 3px #86bfab55}
.meta{padding:18px 0}
.grid{display:grid;grid-template-columns:32fr 68fr;gap:24px;align-items:start}
img,video{width:100%;aspect-ratio:7/4;border-radius:12px;display:block;object-fit:contain;background:#132323}
figure{margin:0}figure+figure{margin-top:13px}
figcaption,summary{font-weight:600;font-size:15px;margin:0 0 7px}
audio{width:100%;height:44px}
.bar{margin-top:14px}
p{margin:8px 0}
summary{cursor:pointer}
details,.levels{padding:16px 20px;margin-top:18px;border-radius:12px;background:#fff}
details summary{margin:0}
.levels{display:grid;gap:8px;grid-template-columns:70px 1fr;align-items:center;font-size:14px}
.levels svg{width:100%;height:48px;background-size:19.23% 100%;background-image:linear-gradient(to right,#d6e3df 1px,transparent 1px)}
[hidden]{display:none!important}
@media(max-width:740px){main{padding:18px}.grid{display:flex;flex-direction:column;gap:16px}aside{display:grid;gap:12px;grid-template-columns:1fr 1fr}aside,article{width:100%}figure+figure{margin-top:0}body{font-size:14px}nav{gap:6px}button{padding:7px 11px}.levels{padding:12px;grid-template-columns:58px 1fr}}
"""
script="""
const players=[...document.querySelectorAll("video,audio")],notice=document.getElementById('notice');
function pause(){players.forEach(p=>p.pause())}
function show(id){
 pause();
 document.querySelectorAll('section').forEach(s=>s.hidden=s.id!==id);
 document.querySelectorAll('nav button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.show===id)));
}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>show(b.dataset.show));
const silent=document.getElementById('silent'),sound=document.getElementById('source'),out=document.getElementById('v06');
async function compare(source){
 pause();notice.textContent='';
 const group=source?[silent,sound,out]:[silent,out];
 out.muted=source;
 try {
  group.forEach(p=>p.currentTime=0);
  await Promise.all(group.map(p=>p.play()));
  notice.textContent=source?'正在听原音轨':'正在听成片音轨';
 } catch(e){pause();notice.textContent='请用浏览器打开，或用播放器单独播放。'}
}
document.getElementById('sourceBtn').onclick=()=>compare(true);
document.getElementById('outputBtn').onclick=()=>compare(false);
out.onended=()=>{out.muted=false;pause();notice.textContent='播放结束'};
document.getElementById('stopBtn').onclick=()=>{pause();out.muted=false;notice.textContent='已暂停'};
show('s05');
"""
parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>雨后庭院 · H3 参考素材对比</title><style>',style,'</style><main><header><div><small>MINIMAX H3　/　REF2VA</small><h1>雨后庭院 · 输入与成片</h1></div><nav><button data-show="s05">05　双图参考</button><button data-show="s06">06　视频与音频</button></nav></header>']
test='--layout-test' in sys.argv
for idx in ['05','06']:
    report=root/'logs/comfy/accept-h3'/((idx if not test else '05')+'.acceptance.json')
    d=json.loads(report.read_text())
    folder=Path(d['folder'])
    preview=folder/'h3-vscode.mp4'
    assert hashlib.sha256(preview.read_bytes()).hexdigest()==d['clips'][preview.name]['sha256']
    poster='data:image/jpeg;base64,'+base64.b64encode(subprocess.check_output([root/'bin/ffmpeg','-v','error','-ss','2','-i',preview,'-frames:v','1','-q:v','3','-f','image2pipe','-vcodec','mjpeg','pipe:1'])).decode()
    p=json.loads((here/(idx+'-api.json')).read_text())['prompt']
    params=p['3']['inputs']
    seed=p['1']['inputs']['seed']
    tag='双图合成 · 原生声音' if idx=='05' else '视频参考 · 锁定独立音轨'
    time=round(d['elapsed_seconds'])
    parts.append(f'<section id="s{idx}"><div class="meta"><b>{tag}</b><span>1344 × 768　/　24 fps　/　124 帧　/　50 步　/　种子 {seed}</span></div><div class="grid"><aside>')
    a=here/'input'
    if idx=='05':
        for filename,caption in [('h3-first.png','图 1　庭院与陶碗'),('h3-ref-chime.png','图 2　玻璃风铃')]:
            parts.append(f'<figure><figcaption>{caption}</figcaption><img src="{data(a/filename,"image/png")}" alt="{caption}"></figure>')
    else:
        wav=a/'h3-ref-bell.wav'
        parts.append(f'<figure><figcaption>参考视频　无声</figcaption><video muted id="silent" playsinline controls src="{data(a/"h3-ref-bowl-silent.mp4","video/mp4")}"></video></figure><figure><figcaption>输入音轨　风铃</figcaption><audio id="source" controls src="{data(wav,"audio/wav")}"></audio></figure>')
    parts.append(f'</aside><article><figure><figcaption>生成结果　/　有声预览</figcaption><video id="v{idx}" poster="{poster}" playsinline controls src="{data(preview,"video/mp4")}"></video></figure>')
    if idx=='05':
        parts.append('<p>对照两张图，观察石台上的陶碗、风铃的玻璃外形和蓝色纸签。风铃上沿有部分出框。</p>')
    else:
        parts.append('<div class="bar"><button id="sourceBtn">看两段视频 · 听原音轨</button><button id="outputBtn" class="play">听成片音轨</button><button id="stopBtn">暂停</button></div><small id="notice" aria-live="polite">两个试听按钮都会从头开始播放。</small>')
    parts.append('</article></div>')
    if idx=='06':
        corr=0 if test else json.loads((folder/'references.json').read_text())['driving_audio_vs_output']['rms_envelope_pearson']
        parts.append('<div class="levels"><b>输入</b>'+energy(wav,'#a95a23')+'<b>成片</b>'+energy(folder/'h3.mp4','#117664')+f'</div><small>音量变化按各自峰值缩放，横轴每格 1 秒。每 20 毫秒计算一次均方根，输入与原片的相关系数为 {corr:.3f}。该指标仅反映音量变化是否同步。</small>')
    parts.append(f'<details><summary>提示词与生成时间</summary><p>{html.escape(params["prompt"])}</p><small>四卡提交到保存共 {time} 秒。05 包含模型加载，06 复用已启动的服务。播放使用调整响度后的预览版。</small></details></section>')
parts+=['</main><script>',script,'</script></html>']
out=root/('tmp/comfy/layout.html' if test else 'outputs/h3/Ref2VA-compare-20261213.html')
out.write_text(''.join(parts))
print(out,out.stat().st_size)
