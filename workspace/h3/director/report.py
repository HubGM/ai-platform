from boards import *
import os
def link(d,file):
    return os.path.relpath(Path(d)/file,out)
m=read(out/'metrics.json')
dest=m['dest']
fold=m['board']
reused=read(out/'reuse.json')
s=f"""# 雾散时 · 从中文故事到 30 秒有声短片

[原声成片]({link(dest,'h3.mp4')}) · [有声预览]({link(dest,'h3-vscode.mp4')}) · [单独看第二场]({link(reused['dest'],'h3-vscode.mp4')}) · [下载离线分镜编辑页]({link(fold,'editor.html')}) · [操作指南](../../../../docs/h3/COMFYUI.md)

![两场六镜](board.jpg)

工作流 32 使用与本地 FLUX.2 Klein 一同部署的 Qwen3 文本模型进行规划，Klein 使用主图与侧面图生成首帧。33 复用镜头表和六幅分镜，再用 H3 FL2VA FrameTurbo4 独立生成各镜头。每场内画面直切、声音交叉淡化 125 毫秒，两场之间直接切换。样片是 1344 × 768、24 fps，共 720 帧。

## 分镜选择

[第一次](initial.jpg) 只写红帆船，模型给出了红色货船。[第二次](joint.jpg) 明确帆的颜色和形状，红帆却提前出现在开头。[逐场规划](board.jpg) 将故事写成两行，每次只向模型提供其中一场，保留同一份人物设定。第三版红帆按预期在第二场出现。文字和规划方式都改过，无法单独归因于其中一项。

最终使用的故事如下。

{read(Path(fold)/'direction.json')['request']['story'].replace(chr(10),chr(10)*2)}

[原始镜头表]({link(fold,'shots.txt')}) · [双语提示词和参数]({link(fold,'direction.json')}) · [已拆镜的可编辑工作流]({link(fold,'film-workflow.json')}) · [故事直出工作流]({link(dest,'workflow.json')})

## 时间和资源

| 项目 | 实测 |
|---|---:|
| 32 从故事到六张分镜 | {m['board_s']:.1f} 秒 |
| 其中 Qwen3 进程内加载与规划 | {m['planner_s']:.1f} 秒 |
| 33 使用已选分镜到保存，含 H3 冷启动 | {m['video_s']:.1f} 秒 |
| 其中六镜引擎时间合计 | {m['engine_s']:.1f} 秒 |
| 只导出第二场并复用原片 | {reused['elapsed']:.2f} 秒 |

拆镜和分镜使用 GPU 8。视频推理使用 GPU 5、8、6、9。采样中最高单卡显存 {m['peak_GiB']:.2f} GiB、温度 {m['peak_C']:.0f} °C。监控进程中断后按原任务编号恢复，16:58:46 至 16:59:06 UTC 存在采样空档，真实峰值可能更高。计时不含前两次调整故事的试验。

## 逐镜验收

| 秒 | 运镜与声音提示 | 引擎耗时（秒） | 音频均方根（dBFS） |
|---|---|---:|---:|
"""
for shot in m['shots']:
    s+=f"| {shot['start']}–{shot['start']+5} | {shot['action']} | {shot['engine_s']:.2f} | {shot['rms_dbfs']:.1f} |\n"
s+=f"""
[每秒抽帧](frames.jpg) · [性能数据](metrics.json) · [音视频检测]({link(dest,'validation.json')}) · [复用记录](reuse.json)

两个版本的成片均已解码并检测音频。表内的声音描述来自生成指令，未做人工听审。抽帧检查可见首场灯塔与远处的烟雾状物体，部分镜头间栈桥和灯塔的距离不连续。约 20–24 秒，角色转头看向船，焦点转向远处的帆。25 秒切回人物微笑的镜头，最后几秒笑容变淡。角色服装较稳定，面部一致性未定量测量。

## 修改一场

下载编辑页后，用 Chrome 或 Edge 离线打开。只修改指定镜头的动作与声音，在右上角选择导出范围，再把 JSON 拖回同一台服务器上的 ComfyUI。页面本身不会提交任务。

[桌面预览](editor.png) · [手机预览](mobile.png) · [直接下载第二场工作流]({link(fold,'film-scene-2.json')})

浏览器导出的第二场已重新载入并提交验证。三段原片哈希与全片的第 4–6 镜相同，测试期间 H3 服务保持关闭。改变动作或提示词后，涉及的镜头需要重新生成。
"""
(out/'README.md').write_text(s)
