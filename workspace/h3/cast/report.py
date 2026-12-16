from build import root, here, out, checks, read
from pathlib import Path
import csv,shutil
m=[checks(key) for key in ['26','27']]
def relative(p):
    return Path(p).relative_to(root/'outputs/h3')
def lin(k,caption):
    item=m[k]
    key=item['workflow']
    folder=relative(item['folder'])
    return f"- {caption}　[有声预览](../../{folder}/h3-vscode.mp4) · [标准成片](../../{folder}/h3.mp4) · [抽帧]({key}-overview.jpg) · [接点特写]({key}-joins.jpg) · [参数与缓存](../../{folder}/shots.json) · [相邻帧亮度变化]({key}-motion.csv)"
def row(item):
    a,b=item['times'][:2]
    c='复用' if len(item['times'])<3 else f"{item['times'][2]:.2f}"
    return f"| {item['workflow'][:2]} | {a:.2f} | {b:.2f} | {a+b:.2f} | {c} | {item['elapsed']:.1f} | {item['preview_lufs']} |"
comparisons=[]
for i in range(2):
    for item in m:
        j=item['joins'][i]
        comparisons.append(f"| {j['time']} 秒 | {item['workflow'][:2]} | {j['raw_delta']:.2f} | {j['raw_delta_at_fade']:.2f} | {j['peak_during_fade']:.2f} | {j['rms_dbfs']:.1f} |")
shutil.copyfile(root/'logs/h3/cast/board.jpg',out/'board.jpg')
text=f"""# 晨雾灯塔 · 三镜人物与镜头衔接

[下载同步回看页](review.html) · [使用指南](../../../../docs/h3/COMFYUI.md)

下载 HTML 后用 Chrome 或 Edge 打开，切换听左侧或右侧音轨。循环按钮会播放接点前后各一秒，可配合慢放和单帧查看。回看页使用 840 × 480 代理视频。以下成片为 1344 × 768、24 fps、360 帧。

{lin(0,'26　独立首帧')}
{lin(1,'27　首尾衔接')}

![海港中景、人物近景、灯塔远景](board.jpg)

{(here/'observations.md').read_text().strip()}

## 接点画面与声音

| 接点 | 模板 | 原片末帧到下一镜首帧 | 第 121 帧与下一镜首帧之差 | 接点附近最大相邻帧差 | 接点电平 dBFS |
|---|---|---:|---:|---:|---:|
{chr(10).join(comparisons)}

同一组镜头的接点比较使用 336 × 192 灰度画面，逐像素计算亮度差绝对值再取平均，范围 0–255。第一项比较两条独立原片衔接端的画面。第二项比较前一镜第 121 帧和下一镜首帧。第三项统计从成片接点前一帧到接点后第四帧的相邻帧变化。声音按接点前后各 100 毫秒的双声道均方根电平统计。低画面差值仅表示构图和明暗更接近，不能证明人物身份一致或运动自然。

## 时间与资源

| 模板 | 第一镜秒数 | 第二镜秒数 | 前两镜合计 | 第三镜秒数 | 提交至保存秒数 | 预览 LUFS |
|---|---:|---:|---:|---:|---:|---:|
{row(m[0])}
{row(m[1])}

使用 GPU 5、8、6、9 运行 FL2VA FrameTurbo4，TP2 × USP2。每 3 秒采样，单卡最高记录 {max(max(k['peak_GiB'].values()) for k in m):.2f} GiB、最高 {max(k['peak_C'] for k in m):.0f} °C。短时峰值可能漏采。详见 [26 记录](26.json) 和 [27 记录](27.json)。26 的提交时间为首次生成，当前直切版复用全部三段，另用 {m[0]["remux_elapsed"]:.1f} 秒合成，见 [直切版记录](26cut.json)。

各镜时间来自引擎日志。先跑 26 初版，包含约 361 秒冷启动，27 沿用同一后端。二者使用相同的三张图、动作提示词和逐镜种子 121526–121528，末镜输入完全相同，已对比原片 SHA-256。两次提交耗时不可直接作为加速比。前两镜也仅各测一次，可能受预热影响。

[分镜请求](../../comfyui/storyboards/cast-20261215-a/request.json) · [分镜种子与文件哈希](../../comfyui/storyboards/cast-20261215-a/result.json)

三张虚构人物分镜由本机 Klein 生成，B、C 都参考 A。26 成片使用直切，27 使用四帧画面淡化，两版都用 125 毫秒音频淡化。三段各自生成环境声，音量和声场可能变化。
"""
(out/'README.md').write_text(text)
