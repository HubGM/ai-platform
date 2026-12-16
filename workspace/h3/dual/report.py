"""Create the paired benchmark after both browser checks have finished."""
import ast
import base64
import csv
import datetime as dt
import json
from pathlib import Path
import re

root=Path(__file__).resolve().parents[3]
log=root/'logs/h3/longform'
out=root/'outputs/h3/experiments/dual-20261215'
out.mkdir(mode=0o700,exist_ok=True)
def read(p):
    return json.loads(p.read_text())
def startup(key):
    s=(log/f'{key}.events').read_text()
    start=dt.datetime.fromisoformat(re.search(r'([\d-]+ [\d:]+) H3 startup',s)[1])
    first=re.search(r'INFO (\d\d-\d\d [\d:]+).*?Video sampling params',s)[1]
    return (dt.datetime.fromisoformat(f'{start.year}-{first}')-start).total_seconds()
def summarize(key):
    data=read(log/f'{key}.metrics.json')
    framing=read(log/f'{key}.framing.json')
    data.update(startup=round(startup(key)),keep=framing['keep_pct'])
    return data
def media_row(data):
    p=Path(data['folder']).relative_to(root/'outputs/h3')
    return ' · '.join(f'[{name}](../../{p}/{f})' for name,f in [('有声预览','h3-vscode.mp4'),('标准 MP4','h3.mp4'),('全片抽帧','overview.jpg'),('接点抽帧','boundaries.jpg'),('工作流','workflow.json'),('接点数据','continuity.json')])
def gpu_rows(key):
    with (log/f'{key}-samples.csv').open() as f:
        records=list(csv.reader(f))[1:]
    assert {int(r[1]) for r in records}=={8,9}
    for card in [8,9]:
        g=[r for r in records if int(r[1])==card]
        yield [key[:2],card,len(g),round(max(float(r[2]) for r in g)/1024,2),max(float(r[4]) for r in g),max(float(r[5]) for r in g)]
peaks=[]
cases=[]
rows=[]
links=[]
audio=[]
data=[]
for key in ['20pair','21pair']:
    ref=summarize(key[:2])
    dual=summarize(key)
    folder=Path(dual['folder'])
    job=read(folder/'api.json')['prompt']
    assert job==read(Path(ref['folder'])/'api.json')['prompt']
    assert dual['image_sha256']==ref['image_sha256']
    results=[ast.literal_eval(l.split(' ',1)[1]) for l in (log/f'{key}.playback').read_text().splitlines() if l.startswith('h3')]
    assert len(results)==2 and all(r['status']=='ended' and r['audioPeak']>.001 and abs(r['duration']-dual['seconds'])<.08 and r['frames']==dual['seconds']*24 for r in results)
    manifest=read(folder/'continuation.json')
    instructions=job['3']['inputs']['script'].splitlines()
    script=[dict(time=w['visible']/24,text=v) for w,v in zip(manifest['windows'],instructions)]
    assert len(script)==dual['windows']
    cases.append(dict(seconds=dual['seconds'],elapsed=dual['elapsed'],engine=dual['engine'],script=script,
        audio=dual['audio_db'],src=base64.b64encode((folder/'h3-vscode.mp4').read_bytes()).decode()))
    peaks.extend(gpu_rows(key))
    for desc,s in [('双卡',dual),('四卡',ref)]:
        rows.append(f"| {key[:2]} · {desc} | {s['seconds']} 秒 | {s['windows']} | {s['startup']} | {s['engine']:.1f} | {s['elapsed']:.1f} | {s['keep']}% |")
        data.append(s)
    links.append(f"- {key[:2]} · 双卡 {dual['seconds']} 秒　"+media_row(dual))
    audio.append(f"- {key[:2]} 的标准版为 {dual['raw_lufs']} LUFS，有声预览为 {dual['preview_lufs']} LUFS。预览和标准 MP4 都在浏览器中播放到结尾，均检测到音频信号。")
with (out/'gpu.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['workflow','gpu','samples','peak_GiB','peak_W','peak_C'])
    w.writerows(peaks)
(out/'measurements.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
html=(root/'workspace/h3/longform/player.html').read_text().replace('REF2VA','REF2VA　·　GPU 8 + 9').replace('连续镜头回看','双卡连续镜头').replace('paper-boat-','dual-boat-')
(out/'review.html').write_text(html.replace('__DATA__',json.dumps(cases,ensure_ascii=False).replace('</','<\\/')))
timings=[(root/'logs/h3/dual'/f'preload-{part}.log').read_text().splitlines() for part in ['transformer','encoder']]
elapsed=(dt.datetime.fromisoformat(timings[-1][-1].split()[0])-dt.datetime.fromisoformat(timings[0][0].split()[0])).total_seconds()
doc=f'''# GPU 8、9 双卡连续有声视频实测

[离线回看](review.html) · [显存与功耗](gpu.csv) · [完整指标](measurements.json) · [四卡原始记录与三机位对照](../longform-20261214/README.md)

{chr(10).join(links)}

## 同一工作流对照

| 工作流 | 视频时长 | 窗口数 | 启动到采样（秒） | 引擎（秒） | 提交到保存（秒） | 黄色区域满足条件的抽帧占比 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

双卡使用 TP2、USP1、文本编码器 TP2 按层卸载和双卡 VAE 分块。四卡是此前的 TP2、USP2 和文本编码器 TP4 结果。两次均用 Ref2VA、RefTurbo4、1344 × 768、24 fps、种子 121430。已比对输入图的 SHA-256 和完整节点参数。每个时长各提交一次原生续接请求，不复用成片。工作流 20 为 720 帧，21 为 1440 帧。每次运行前都重启了推理进程。

双卡最高显存采样值为 {max(r[3] for r in peaks):.2f} GiB，最高温度为 {max(r[5] for r in peaks):.0f} °C。每 3 秒采样，可能遗漏瞬时峰值。四卡与双卡的启动缓存、日期和同机负载不同，比较推理速度请看引擎列。每组只做了一次成功测量。

## 权重预读

双卡首次启动前的顺序预读耗时 {elapsed:.0f} 秒，涵盖约 125 GiB 的相关文件，期间没有申请显卡。预读结束时 8 号卡正在忙，预检拦截了启动。约 14 分钟后两张卡都空闲，当时约 120 GiB 权重仍在缓存。表中工作流时间不含预读或等卡时间。第二次重启沿用系统缓存。此前双卡工作流 22 的 FL2VA 启动到采样为 {startup('22'):.0f} 秒，模型分区不同，无法据此精确推断预读加速倍数。

在项目目录运行 `bin/h3-preload Ref2VA --status` 查看缓存，去掉 `--status` 可手动预读。工作流 22 使用 `FL2VA`。预读按需进行，不锁内存。共享服务器可能随时回收文件缓存。启动前仍需检查显卡使用情况。

### 为什么第二次启动快了约 10 分钟

| 日志阶段 | 首次启动 | 释放显存后重启 |
|---|---:|---:|
| 主模型 13 个分片 | 11 秒 | 10 秒 |
| 文本编码器 14 个分片 | 509 秒 | 11 秒 |
| 启动到首次采样合计 | {startup('20pair'):.0f} 秒 | {startup('21pair'):.0f} 秒 |

第一次加载期间，文本编码器对应文件的缓存量一度从 53.1 GiB 降到 20.9 GiB。两次启动时间相差 {startup('20pair')-startup('21pair'):.0f} 秒，其中约 498 秒来自编码器分片加载。建议集中生成同一分区的任务，减少重复加载。若正在等待显卡分配，手动预读可以把部分读盘工作放到等待时段。不要根据缓存总量承诺固定启动时间。

## 音频和构图

{chr(10).join(audio)}

抽帧指标延用纸船场景的筛查条件，每秒取 4 帧，在 280 × 160 缩略图中寻找面积至少占 0.45%、距离边缘至少 2 像素的最大连续暖黄色区域。光线、水面反射和景别会改变数值。双卡 30 秒样片后段可见纸船出现在草地上，建议回看 22–28 秒。60 秒样片中，纸船几次移出左侧边缘，最后几秒也未始终保持入画。请结合抽帧和视频判断主体是否出画、重复或形变。需要固定构图时可选 22，每 10 秒切换机位。
'''
(out/'README.md').write_text(doc.replace('延用','沿用'))
print(*rows,*peaks,sep='\n')
