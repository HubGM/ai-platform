from pathlib import Path
import json,base64,ast,csv,datetime as dt,hashlib
here=Path(__file__).resolve().parent
root=here.parents[2]
log=root/'logs/h3/longform'
out=root/'outputs/h3/experiments/longform-20261214'
out.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
samples=[]
for fn in log.glob('*-samples.csv'):
    with fn.open() as f:
        for row in list(csv.reader(f))[1:]:
            if len(row)==6:
                samples.append([dt.datetime.strptime(row[0],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=dt.timezone.utc).timestamp()]+[float(x) for x in row[1:]])
cases=[];table=[];links=[];csvrows=[];gpu=[];summ=[]
for i in ['20','21']:
    d=read(log/(i+'.metrics.json'))
    h=read(root/f'logs/comfy/accept-h3/{i}.history.json')
    messages=h['status']['messages']
    start,end=[a[-1]['timestamp']/1000 for a in (messages[0],messages[-1])]
    s=[row for row in samples if start<=row[0]<=end]
    for card in sorted(set(int(r[1]) for r in s)):
        g=[r for r in s if r[1]==card]
        if g:gpu.append([i,card,len(g),round(max(r[2] for r in g)/1024,2),max(r[4] for r in g),max(r[5] for r in g)])
    mem=max(r[2] for r in s)/1024 if s else 0
    results=[ast.literal_eval(l.split(' ',1)[1]) for l in (log/f'{i}.playback').read_text().splitlines() if l.startswith('h3')]
    assert len(results)==2 and all(r['status']=='ended' and r['audioPeak']>.001 and abs(r['duration']-d['seconds'])<.08 for r in results),results
    folder=Path(d['folder']);m=read(folder/'continuation.json')
    job=read(folder/'api.json')['prompt']['3']['inputs']
    instructions=job['script'].splitlines()
    scripts=[dict(time=w['visible']/24,text=v) for w,v in zip(m['windows'],instructions)]
    assert len(scripts)==d['windows']
    cases.append(dict(seconds=d['seconds'],elapsed=d['elapsed'],engine=d['engine'],script=scripts,
        audio=d['audio_db'],src=base64.b64encode((folder/'h3-vscode.mp4').read_bytes()).decode()))
    p=folder.relative_to(root)
    links.append(f"- {i}　[有声预览](../../../../{p}/h3-vscode.mp4) · [标准 MP4](../../../../{p}/h3.mp4) · [模型原片](../../../../{p}/h3-native.mp4) · [分段接点](../../../../{p}/boundaries.jpg) · [全片抽帧](../../../../{p}/overview.jpg) · [配置](../../../../{p}/continuation.json)")
    table.append(f"| {i} | {d['seconds']} 秒 | {d['windows']} | {d['native_frames']} → {m['frames']} | {d['elapsed']:.1f} | {d['engine']:.1f} | {mem:.1f} |")
    largest=max(d['boundaries'],key=lambda r:r['mae'])
    summ.append(f"- {i}　接点处相邻帧亮度差最大值为 {largest['mae']:.2f}，出现在 {largest['seconds']:.2f} 秒。全片相邻帧亮度差的第 99 百分位为 {d['p99_change']:.2f}。最安静一秒的均方根电平为 {d['quietest_second_db']:.1f} dBFS。")
    for joint in d['boundaries']:csvrows.append([i,*joint.values()])
for dest,cols,rows in [('boundaries.csv',['workflow',*joint.keys()],csvrows),('gpu.csv',['workflow','gpu','samples','peak_GiB','peak_W','peak_C'],gpu)]:
    with (out/dest).open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(cols);writer.writerows(rows)
assert cases[0]['script']==cases[1]['script'][:6]
(out/'review.html').write_text((here/'player.html').read_text().replace('__DATA__',json.dumps(cases,ensure_ascii=False).replace('</','<\\/')))
md="""# 纸船 · H3 连续有声视频

[离线回看](review.html) · [接点数据](boundaries.csv) · [显卡峰值](gpu.csv)

下载回看页后用浏览器打开，单击分段脚本即可从接点前一秒播放。支持慢放、逐帧和音量时间轴。动作文字是生成指令，模型可能没有逐项呈现。

| 工作流 | 成片 | 窗口 | 原片 → 成片帧数 | 工作流秒数 | 引擎秒数 | 单卡最高显存 GiB |
|---|---:|---:|---:|---:|---:|---:|
"""+'\n'.join(table)+"""

两条连续长片均计入冷启动和从磁盘读取权重的时间。21 首次运行在第 11 窗触发 600 秒执行超时，表中只统计将个人 RefTurbo4 执行超时调至 2400 秒后重新生成的成功任务。显存约每 3 秒采样一次，短峰值可能遗漏。表中每个时长各保留一次成功运行，不能仅按总耗时估算下一次任务。

"""+'\n'.join(links)+"""

## 抽帧观察

纸船在两条片中都曾从左侧出画。60 秒版中，船还出现在池边地面，片尾出现了两只船。建议重点回看 23–29 秒和 56–60 秒，判断是否符合预期。连续生成适合探索镜头运动，有固定主体数量和位置要求时需逐段检查。

## 续接与评测

两条片子各自发起一次 Ref2VA 请求，沿用同一张纸船图、种子 121430 和前六段指令。四卡编号见 gpu.csv。TP 2，USP 2，RefTurbo4，每窗 4 步，1344 × 768，24 fps。窗口上限 158 帧，下一窗沿用前一窗的 39 帧音视频潜变量，隐藏重叠部分，每窗最多新增 119 帧。模型原片保留完整的帧数，成片裁掉超出目标时长的片尾，最后 0.15 秒声音淡出。每个文件夹保留了 workflow.json、api.json 和 continuation.json。

"""+'\n'.join(summ)+"""

亮度差按 224 × 128 灰度图的逐像素绝对差均值计算，范围 0–255。接点前后电平各取 100 毫秒。数字只能帮助定位需要回看的位置，无法证明主体一致、声画同步或没有可闻接缝。每一行接点图从左至右分别取接点前 3 帧、前 1 帧、接点与后 2 帧。日志在项目 logs/h3/longform 下。

## 启动与资源

60 秒任务早先在生成阶段超时，再次启动时碰到其他任务占用，随后又遇到共享磁盘读取过慢触发 600 秒启动超时。失败尝试不计入耗时。个人四卡服务现将单阶段启动、整体启动和 ComfyUI 冷启动等待上限分别设为 1950、2100、2400 秒。仅 RefTurbo4 的执行等待上限改为 2400 秒，同步视频请求上限改为 2700 秒。测试只在四卡连续空闲后提交，监控程序发现其他用户进入时会让测试退出。
"""
(out/'README.md').write_text(md)
print(*table,*summ,sep='\n')
