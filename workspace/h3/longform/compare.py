"""Extend the native benchmark with the matched 3-view trials."""
from pathlib import Path
from report import root,here,out,log,read,samples,json,base64,ast,csv,dt

cases=[];table=[];links=[];gpu=[]
for i in ['20','21','22','22b']:
    d=read(log/f'{i}.framing.json')
    folder=Path(d['folder'])
    p=folder.relative_to(root)
    fixed=i.startswith('22')
    title={'20':'20 连续','21':'21 连续','22':'22 三机位','22b':'22 三机位（复用前三镜）'}[i]
    if fixed:
        h=read(root/f'logs/comfy/accept-h3/{i}.history.json')
        messages=h['status']['messages']
        start,end=[a[-1]['timestamp']/1000 for a in (messages[0],messages[-1])]
        s=[row for row in samples if start<=row[0]<=end]
        cards=sorted(set(int(r[1]) for r in s))
        assert cards==[8,9],cards
        for card in cards:
            g=[r for r in s if r[1]==card]
            gpu.append([i,card,len(g),round(max(r[2] for r in g)/1024,2),max(r[4] for r in g),max(r[5] for r in g)])
        peaks='、'.join(f"GPU {row[1]} 为 {row[3]} GiB" for row in gpu if row[0]==i)
        links.append(f"- {title} {d['seconds']} 秒采样显存峰值为 {peaks}。最低切点电平 {min(d['cut_audio_db']):.1f} dBFS，取切点两侧各 50 毫秒。")
        results=[ast.literal_eval(l.split(' ',1)[1]) for l in (log/f'{i}.playback').read_text().splitlines() if l.startswith('h3')]
        assert len(results)==2 and all(r['status']=='ended' and r['audioPeak']>.001 and abs(r['duration']-d['seconds'])<.08 for r in results),results
        shots=read(folder/'shots.json')['shots']
        instructions=read(folder/'api.json')['prompt']['3']['inputs']['script'].splitlines()
        script=[dict(time=x['start_frame']/24,text=x['view']+' · '+v) for x,v in zip(shots,instructions)]
        assert len(script)==d['seconds']//10
        cases.append(dict(seconds=d['seconds'],elapsed=d['elapsed'],engine=d['engine'],script=script,
            audio=d['audio_db'],src=base64.b64encode((folder/'h3-vscode.mp4').read_bytes()).decode()))
        links.append(f"- {title} {d['seconds']} 秒　[有声预览](../../../../{p}/h3-vscode.mp4) · [标准 MP4](../../../../{p}/h3.mp4) · [全片抽帧](../../../../{p}/overview.jpg) · [镜头来源](../../../../{p}/shots.json) · [构图采样](../../../../{p}/framing.csv)")
        engine=d['engine']
    else:
        engine=read(log/f'{i}.metrics.json')['engine']
    table.append(f"| {title} | {d['seconds']} 秒 | {d['samples']-d['flagged']} / {d['samples']} | {d['keep_pct']:.1f}% | {d['elapsed']:.1f} | {engine:.1f} |")
assert cases[0]['script']==cases[1]['script'][:3]
with (out/'gpu.csv').open('a',newline='') as f:csv.writer(f).writerows(gpu)
template=(here/'player.html').read_text().replace('REF2VA','FL2VA').replace('连续镜头','三机位').replace('原声音量','混音电平').replace('续接位置','切镜位置').replace('个窗口','个镜头').replace('分段文字为生成指令，时间取自实际续接记录。','60 秒版复用前三镜，仅计后三镜生成及全片剪辑。').replace('paper-boat-','paper-boat-fixed-')
(out/'fixed.html').write_text(template.replace('__DATA__',json.dumps(cases,ensure_ascii=False).replace('</','<\\/')))
with (out/'README.md').open('a') as f:
    f.write("""
## 固定机位与连续生成对照

[三机位离线回看](fixed.html) · [连续镜头离线回看](review.html)

| 模式 | 成片 | 符合条件的抽帧 | 占比 | 工作流秒数 | 新生成部分引擎秒数 |
|---|---:|---:|---:|---:|---:|
"""+'\n'.join(table)+"""

在这组纸船素材中，三机位版本的抽帧都能看到纸船，涟漪和倒影随镜头变化。每 10 秒换一次构图，后半段重复同一组视角，动作有所变化。想看连续运镜可选 20、21。希望纸船持续留在画面里可选 22。

30 秒版从提交到第一条采样请求约 26 分钟，包含从机械盘冷加载权重。前三镜推理分别用时 182.83、157.80、157.57 秒。随后 60 秒版复用了前 3 个单镜文件并逐一核对 SHA-256，重新生成后 3 镜分别用时 157.57、157.47、157.32 秒。六个单镜文件的摘要各不相同。

每秒抽 4 帧，缩至 280 × 160，检查最大连续暖黄色区域是否占画面至少 0.45% 且与四边至少间隔 2 像素。这个指标用来筛查本例纸船出画的位置。光线、反光和景别会干扰判定，不能据此判断身份一致性或泛化到其他素材。

12 月 14 日的 20、21 使用四卡，12 月 15 日的 22 仅使用 GPU 8、9。双卡启动参数为 TP2、USP1、文本编码器 TP2、VAE 双卡分块、cuDNN Attention。文本编码器权重按层调入，主模型保留在 GPU。预检会拒绝使用已有计算任务的显卡，测试期间约每 3 秒采集一次显存、功耗和温度。60 秒任务在 04:03:37 至 04:03:49 UTC 之间采样中断约 12 秒，已按同一个任务编号恢复记录。生成一直在继续。采样峰值可能低于瞬时峰值。

工作流 22 用 FL2VA FrameTurbo4 分镜生成，每个镜头以同一张图约束起止。每镜 243 帧取前 240 帧，画面每 10 秒切换，声音用额外 125 毫秒交叉淡化。60 秒版用校验通过的前三镜续做后三镜，复用了已加载的模型。两种模式使用的卡数、模型、提示词、图像约束及缓存条件不同，时间仅反映这次实际等待。gpu.csv 中 22b 对应 60 秒版。

"""+'\n'.join(links)+'\n')
print(*table,sep='\n')
