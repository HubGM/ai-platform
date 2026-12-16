from pathlib import Path
from datetime import datetime
import ast,base64,csv,json,re,sys,subprocess
import array,math
root=Path(__file__).resolve().parents[3]
here=Path(__file__).resolve().parent
logs=root/'logs/h3/longform'
out=root/'outputs/h3/experiments/steady-20261215'
tmp=root/'tmp/longform/steady'
tmp.mkdir(mode=0o700,exist_ok=True)
def read(p):return json.loads(p.read_text())
def proxy(i):
    log=root/'logs/h3/steady/prompt-only/23.metrics.json' if i=='prompt' else logs/f'{i}.metrics.json'
    source=Path(read(log)['folder'])/'h3-vscode.mp4'
    video=tmp/f'{i}.mp4'
    if not video.exists() or video.stat().st_mtime<source.stat().st_mtime:
        part=tmp/f'{i}.part.mp4'
        subprocess.run([root/'bin/ffmpeg','-y','-v','error','-nostdin','-xerror','-i',source,
            '-vf','scale=840:480:flags=lanczos','-vcodec','libx264','-preset','veryfast','-threads','4','-crf','19',
            '-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',part],check=True)
        part.replace(video)
    return video
def preview_data(k,meta):
    """Measure the exact preview audio the offline player will use."""
    path=proxy(k)
    pcm=array.array('h',subprocess.check_output([root/'bin/ffmpeg','-nostdin','-v','error','-xerror',
        '-i',path,'-vn','-ar','16000','-ac','2','-f','s16le','-']))
    if sys.byteorder!='little':pcm.byteswap()
    assert abs(len(pcm)-meta['count']*8000)<3200
    levels=[]
    for i in range(meta['count']*2):
        part=pcm[4000*i:4000*(i+1)]
        rms=sum(x*x for x in part)/len(part)
        levels.append(round(10*math.log10(max(rms/32768**2,1e-10)),1))
    assert max(levels)>-40
    return dict(meta,key=k,levels=levels,video=base64.b64encode(path.read_bytes()).decode())
if len(sys.argv)>1:
    for k in sys.argv[1:]:print(proxy(k))
    sys.exit()
groups=[];rows=[];gpu=[];links=[];details=[]
for old,new in [('20','23'),('21','24')]:
    clips=[]
    entries=[]
    for k in (old,new):
        met=read(logs/f'{k}.metrics.json')
        folder=Path(met['folder'])
        man=read(folder/('shots.json' if k==new else 'continuation.json'))
        p=read(folder/'api.json')['prompt']
        m=read(out/f'{k}.json')
        results=[ast.literal_eval(s.split(' ',1)[1]) for s in (logs/f'{k}.playback').read_text().splitlines() if s.startswith('h3')]
        assert len(results)==2 and all(r['status']=='ended' and r['audioPeak']>.001 and abs(r['duration']-met['seconds'])<.08 for r in results)
        clips.append(preview_data(k,m))
        entries.append([met['image_sha256'],met['seconds']])
        label={'23':'单机位','24':'单机位 · 复用前三段'}.get(k,'自由运镜')
        rows.append(f"| {k} · {label} | {met['seconds']} 秒 | {m['keep']} / {m['count']} ({m['keep_pct']}%) | {m['center_pct']}% | {m['luma_delta']} | {m['engine']:.1f} | {m['elapsed']:.1f} |")
        path=folder.relative_to(root/'outputs/h3')
        params='shots.json' if k==new else 'continuation.json'
        links.append(f"- {k}　[有声预览](../../{path}/h3-vscode.mp4) · [标准成片](../../{path}/h3.mp4) · [全片抽帧](../../{path}/overview.jpg) · [分段接点](../../{path}/boundaries.jpg) · [指令与参数](../../{path}/{params}) · [采样记录]({k}.csv)")
    assert entries[0]==entries[1]
    actions=[dict(t=w['start_frame']/24,text=s) for w,s in zip(man['shots'],p['3']['inputs']['script'].splitlines())]
    assert len(actions)==len(man['shots'])
    groups.append(dict(seconds=met['seconds'],clips=clips,actions=actions,
        titles=[f'{old} · Ref2VA 自由运镜',f'{new} · FL2VA 固定机位'],
        hint='构图对比使用两种模型和不同指令。'+('右侧复用了已生成的前三段，引擎计时只含新增的 30 秒。' if new=='24' else '左右两侧的引擎计时不适合直接计算加速比。')))
    with (logs/f'{new}-samples.csv').open() as f:
        samples=list(csv.reader(f))[1:]
    assert {int(x[1]) for x in samples}=={5,6,8,9}
    for card in [5,6,8,9]:
        values=[r for r in samples if int(r[1])==card]
        gpu.append([new,card,len(values),round(max(float(r[2]) for r in values)/1024,2),max(float(r[4]) for r in values),max(float(r[5]) for r in values)])
    details.append(f"- {new}　{met['seconds']*24} 帧，标准版 {met['raw_lufs']} LUFS，有声预览 {met['preview_lufs']} LUFS。")
with (out/'gpu.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['workflow','gpu','samples','peak_GiB','peak_W','peak_C']);w.writerows(gpu)
overview=(here/'observations.md').read_text() if (here/'observations.md').exists() else ''
prompt_log=root/'logs/h3/steady/prompt-only'
a=read(prompt_log/'23.metrics.json')
b=read(logs/'25.metrics.json')
ac=read(Path(a['folder'])/'continuation.json')
bc=read(Path(b['folder'])/'continuation.json')
for name in ['prompts','sampling','adapter','model','duration','frames']:
    assert ac[name]==bc[name]
assert a['image_sha256']==b['image_sha256']
assert [w['start'] for w in ac['windows']]==[w['start'] for w in bc['windows']]
assert [(c['window'],c['overlap']) for c in (ac,bc)]==[(158,39),(141,22)]
assert {k:v for k,v in ac['parameters'].items() if k not in ('continuation_window_frames','continuation_overlap_frames')}=={k:v for k,v in bc['parameters'].items() if k not in ('continuation_window_frames','continuation_overlap_frames')}
clips=[]
for k in ('prompt','25'):
    m=read(out/f'{k}.json')
    clips.append(preview_data(k,m))
groups.append(dict(seconds=30,clips=clips,
    titles=['对照 · 重叠 39 帧','25 · 重叠 22 帧'],
    actions=[dict(t=w['visible']/24,text=s.split('\n')[-1]) for w,s in zip(bc['windows'],bc['prompts'])],
    hint='两侧均为 Ref2VA，图、提示词和种子相同。右侧的接点提前约 0.71 秒。引擎耗时为单次实测。'))
html=(here/'view.html').read_text().replace('__DATA__',json.dumps(groups,ensure_ascii=False).replace('</','<\\/'))
(out/'review.html').write_text(html)
with (out/'audio.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['clip','start_seconds','preview_rms_dBFS_16kHz'])
    for group in groups:
        for clip in group['clips']:
            w.writerows([clip['key'],i/8,value] for i,value in enumerate(clip['levels']))
def number(d):return sum(w['end']-w['start'] for w in d['windows'])
def edge(m):return max(t['mae'] for t in m['boundaries'])
def speed_line(m,conf,meta):
    path=Path(m['folder']).relative_to(root/'outputs/h3')
    return f"| [观看](../../{path}/h3-vscode.mp4) | {conf['window']} / {conf['overlap']} | {number(conf)} | {m['engine']:.2f} | {meta['keep_pct']}% | {edge(m):.2f} | [抽帧](../../{path}/overview.jpg) |"
speed_section=f"""## 30 秒原生续接对照

使用同一 Ref2VA 模型、同一张图、同一种子、相同的固定机位提示词和四步配置。两次各自重启服务，保持每段前进 119 帧。缩短重叠也使可见接点提前约 0.71 秒。下表统计引擎计时，排除加载与导出。单次测量可能受编译、预热和系统负载影响。

| 预览 | 窗口 / 重叠帧数 | 含重叠的总帧数 | 引擎秒数 | 黄色区域符合条件 | 最大接点亮度差 | 概览 |
|---|---:|---:|---:|---:|---:|---|
{speed_line(a,ac,read(out/'prompt.json'))}
{speed_line(b,bc,read(out/'25.json'))}

接点亮度差按 224 × 128 灰度图计算接点前后相邻帧的平均像素绝对差。它只定位疑似跳动，不能代替回放。"""
doc=f'''# 四卡长镜头 · 纸船的构图与运动

[下载同步回看页](review.html) · [四卡监控](gpu.csv) · [此前双卡与四卡结果](../dual-20261215/README.md)

用 Chrome 或 Edge 打开下载的 HTML 文件。并排回看使用 840 × 480 的轻量预览，点任一音轨按钮切换声音，拖动时间条或选择下方段落定位。点「听最响处」从当前音轨最响的一段前约一秒开始播放。金色音量条按预览音轨每 125 毫秒的双声道均方根电平绘制，[电平数据](audio.csv) 以 16 kHz 采样。原始成片分辨率为 1344 × 768。

{overview}

| 工作流 | 时长 | 黄色区域符合条件 | 位于中央 | 亮度变化 | 引擎秒数 | 提交至保存秒数 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

{chr(10).join(links)}

## 读表说明

两组使用同一张纸船图、起始种子 121430、1344 × 768、24 fps 和四步采样。20、21 为此前的 Ref2VA 自由运镜，每条一次请求。23、24 用 FL2VA FrameTurbo4，每 10 秒一段，同一张图约束每段的首尾，逐段递增种子。画面和原声在接点处交叉淡化 3 帧（125 毫秒）。该方法模拟固定机位，运动可能在每段末尾回到起点，不适合持续位移或连续对白。

24 校验并复用了 23 的前三段，只计入新增后三段推理和全片合成耗时。20 使用 NUMA 1，21 使用 NUMA 0，23、24 使用 GPU 5、8、6、9，TP2 × USP2。工作流之间的模型、指令、缓存和卡组并不完全相同。构图对照适合选择工作流，不能作为推理加速比。

每秒抽 4 帧，取 280 × 160 图中最大的暖黄色连通区域。占比至少 0.45% 且距离四边至少 2 像素计为符合条件。该区域包围框中心同时落在画面中间一半宽度和一半高度内，才计入中央比例。两项都以全部抽帧为分母。反光、遮挡和光照都会干扰颜色判断。亮度变化为相隔 0.25 秒的逐像素亮度绝对差均值的中位数，取值 0–255。数值降低可能来自机位更稳，也可能是运动变少。上述指标只用于定位回看，不能证明物体身份一致。

{speed_section}

## 运行与音频

本次四卡每 3 秒采样，单卡最高记录 {max(r[3] for r in gpu):.2f} GiB、最高 {max(r[5] for r in gpu):.0f} °C。短时尖峰可能漏采。两个单机位版本均使用模型生成的声音，预览版做了响度调整。

{chr(10).join(details)}
'''
(out/'README.md').write_text(doc)
print(*rows,*gpu,sep='\n')
