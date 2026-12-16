"""Publish local measurement files and user-facing workflow notes."""
from verify import *
import runpy,os
out=root/'outputs/h3/experiments/fasth3-20261214'
info=read(out/'timing.json')
names=['base-cold','base-warm','fast-cold','fast-warm','fast-repeat']
rows=info['records']
lines=['# 四卡 FastH3 Preview 验证','',
'[风铃同步对照页](compare.html) · [原始数据](runs.csv) · [媒体检查与哈希](timing.json)','',
'在 11 模板修改风铃提示词与种子。只接受文字，默认 1344×768、24 fps、请求 5 秒。请保持 FastH3 部署节点开启并使用 Preview，4 步由节点固定。需要首帧、首尾帧或参考素材时继续用原模板。','',
'## 实测记录','',
'|模型与运行状态|工作流耗时|引擎耗时|原片响度|文件|','|---|---:|---:|---:|---|']
for k,label in zip(names,['原生 50 步，冷','原生 50 步，热','FastH3 4 步，冷','FastH3 4 步，热 1','FastH3 4 步，热 2']):
    row=rows[k]
    rel=os.path.relpath(root/row['output'],out)
    lines.append(f"|{label}|{row['workflow_s']:.2f} 秒|{row['engine_s']:.2f} 秒|{row['raw']['lufs']} LUFS|[原片]({rel}/h3.mp4) · [预览]({rel}/h3-vscode.mp4) · [工作流]({rel}/workflow.json)|")
lines.extend(['',f"模型常驻时，原生实测 {info['baseline_warm']['workflow_s']:.1f} 秒，FastH3 两次平均 {info['fast_warm']['workflow_s']:.1f} 秒，工作流加速 {info['warm_speedup']:.2f} 倍。两次冷启动的工作流耗时比为 {info['cold_speedup']:.2f}。冷启动指推理进程未运行时的第一次生成，可能受系统文件缓存影响。",'',
'固定输入为 01 风铃文生视频模板，种子 1209，原生音频，guidance 1。工作流计时从 ComfyUI 开始执行到成片与预览保存完成。引擎计时取 vLLM-Omni 日志。样本只有一条提示词和一个种子，结果不能外推至其他输入模式，也不能证明画质等同。对比页使用调过响度的 MP3 预览，原始 AAC 音频见原片。','',
'## 部署与复现','',
'模型仅从 lfs1 读取。vLLM-Omni 0.34.0，GPU 5、8、6、9，TP 2，Ulysses 2，CUDNN_ATTN，BF16。采用 [FastVideo 官方适配器](https://huggingface.co/FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA/tree/f509e629374cac104e7f62daecce6d1488a3041d) 的 dense-datafree 文件，SHA-256 为 `4ce198c83132251b7fd0de2503823aa49c53983f068318f66cb19eaefb7fcc12`。按照 [vLLM-Omni 0.34.0 配置说明](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/FastVideo/FastH3.md) 启动时合并到 FL2VA，保持默认噪声调度，任务为 t2va。原权重文件保持不变。','',
'ComfyUI 只管理一个本机 8091 后端。切换 01 与 11 将释放旧进程并加载另一种模型，适合同类任务连续提交。默认空闲约 10 分钟后回收显存。','',
'在项目根目录执行 `python3 -B workspace/h3/fast/ready.py --full` 校验适配器。用 01 与 11 在队列空闲时连续生成相同提示词和种子，区分首次和后续请求。实验日志与版本清单位于 `logs/h3/fast`，脚本位于 `workspace/h3/fast`。',''])
(out/'README.md').write_text('\n'.join(lines))
doc=root/'docs/h3/COMFYUI.md'
s=doc.read_text().replace('提供十份模板','提供十一份模板')
if '| 11 FastH3' not in s:
    line=next(x for x in s.splitlines() if x.startswith('| 10 H3 '))
    s=s.replace(line,line+'\n| 11 FastH3 四步文生有声视频 | 只改文本和种子，保留 Preview 与 4 步。适合连续试多版文生视频 |')
s=re.sub(r'<!-- fasth3 -->.*?<!-- endfasth3 -->\n\n','',s,flags=re.S)
rel=os.path.relpath(out,doc.parent)
block=f"""<!-- fasth3 -->
### 11 FastH3 四步文生有声视频

选择 11，修改提示词。需要不同版本时改种子。左侧部署节点保持开启，使用 `FastH3` 和 `Preview`，无需另开服务。保留默认 4 步与 24 fps。这个模板只接受文本。原生模型直接调到 4 步不会加载蒸馏适配器。

11 和 01–06、08–10 共用四张卡，互相切换会重新加载。连续使用 11 可以节省加载时间。实测已加载时平均 {info['fast_warm']['workflow_s']:.1f} 秒，首次 {rows['fast-cold']['workflow_s']:.1f} 秒。07 是独立图片模型。

[风铃离线对比]({rel}/compare.html) · [测量与使用说明]({rel}/README.md)。下载 HTML 后在本机浏览器打开。
<!-- endfasth3 -->

"""
s=s.replace('<!-- results -->',block+'<!-- results -->')
doc.write_text(s)
runpy.run_path(str(root/'workspace/storyboard/guide.py'))
