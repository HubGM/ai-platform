from common import *
import statistics
data=read(out/'metrics.json')
tests=read(out/'reuse.json')
job=read(jobs/'28.history.json')
messages=job['status']['messages']
elapsed=(messages[-1][-1]['timestamp']-messages[0][-1]['timestamp'])/1000
def link(folder):
    return '../../'+str(Path(folder).relative_to(root/'outputs/h3'))
p=link(data['folder'])
src=link(data['board'])
alt=link(tests['alt'])
preview=link(tests['preview'])
scenes=['图室 · 笛声','旋梯 · 登塔','灯室 · 守望','露台 · 归来']
rows=[]
for i,title in enumerate(scenes):
    items=data['times'][i*3:i*3+3]
    rows.append(f"| {i*15}–{(i+1)*15} 秒 | [{title}](scene-{i+1}.jpg) | {' / '.join(format(x['engine'],'.2f') for x in items)} | {sum(x['engine'] for x in items):.2f} | {' / '.join(format(x['raw_join'],'.2f') for x in items[1:])} |")
guide=[x['raw_join'] for x in data['times'] if x['transition']=='guide']
rms=[x['rms_dbfs'] for x in data['times']]
text=f"""# 雾里的归船 · 一分钟人物短片

[原声成片]({p}/h3.mp4) · [有声预览]({p}/h3-vscode.mp4) · [下载交互回看页](review.html) · [使用指南](../../../../docs/h3/COMFYUI.md)

下载 HTML 到本机，在 Chrome 或 Edge 离线打开。点击分镜跳到对应镜头，支持循环本镜、逐帧检查和半速回放。回看页内嵌 1008 × 576 代理视频，原片为 1344 × 768、24 fps、1,440 帧。

![四场分镜，每行一场](board.jpg)

{(here/'observations.md').read_text().strip()}

## 逐场结果

| 时间 | 场景与抽帧 | 各镜引擎秒数 | 合计秒数 | 两处原片接点亮度差 |
|---|---|---:|---:|---:|
{chr(10).join(rows)}

每场 15 秒。前两镜分别从 A 到 B、B 到 C，末镜从 C 自由延续。场内画面淡化 4 帧、声音交叉淡化 125 毫秒。不同场景直接切换，声音在各场首尾淡入淡出。表中亮度差比较上一段原片末帧和下一段首帧，取 224 × 128 灰度像素绝对差的均值，量程为 0–255。八处场内接点的中位数为 {statistics.median(guide):.2f}。这项数据用来找画面变化，不能代替人物一致性或运动质量评审。

[全片抽帧](overview.jpg) · [逐镜数据](shots.csv) · [完整测量](metrics.json) · [镜头参数与原片路径]({p}/shots.json) · [音视频验收]({p}/validation.json)

## 时间和计算资源

- 工作流 28 使用单张 GPU 8 生成 12 张角色分镜，提交到完成 {elapsed:.1f} 秒。每场第一张都参考同一张角色图，后两张参考本场第一张。
- 工作流 29 复用上述 12 张图，全新生成 12 段视频，使用 GPU 5、8、6、9，FL2VA FrameTurbo4。引擎合计 {data['engine']:.2f} 秒，提交至保存 {data['elapsed']:.1f} 秒，包含后端加载与合成。单卡最高记录 {max(data['peak_GiB'].values()):.2f} GiB、{data['peak_C']} °C，约每 3 秒采样一次。
- 标准成片 {data['lufs']['h3.mp4']} LUFS，预览版 {data['lufs']['h3-vscode.mp4']} LUFS。逐镜原声均方根电平从 {min(rms):.1f} 至 {max(rms):.1f} dBFS。检测确认音轨有信号，各种拟音是否符合指令需听审。
- 只测了一套角色和种子。结论限于这条片和当时的设备、缓存条件。

## 缓存与局部修改

- [第一场预览]({preview}/h3-vscode.mp4) 取用前三镜，SHA-256 与全片的原镜头一致。无需启动 H3，提交至保存 {tests['preview_elapsed']:.2f} 秒。
- 将末场改写成红帆船场景，前三场 9 张图的哈希全部不变。只生成了 3 张新图，耗时 {tests['alt_elapsed']:.1f} 秒。[查看备选分镜](alternate.jpg) · [备选记录]({alt}/board.json)。备选场没有替换主片。
- [角色与分镜清单]({src}/board.json) · [从分镜导出的工作流]({src}/film-workflow.json) · [本次成片工作流]({p}/workflow.json)。这些工作流依赖此服务器的本地节点和输入图。
"""
(out/'README.md').write_text(text)
