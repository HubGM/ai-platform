from pathlib import Path
import json
from ready import root
doc=root/'docs/h3/COMFYUI.md'
s=doc.read_text()
assert '提供十一份模板' in s
s=s.replace('左侧「工作流」提供十一份模板。如果浏览器恢复了旧画布，直接打开第一份即可。','左侧「工作流」提供 14 份模板。顶部只显示已经打开的标签。点一下画布空白处并按 W，在「工作流 → 浏览」中选择模板。列表未更新时点面板中的刷新按钮。保留有白点的未保存标签，避免丢失修改。')
key='适合连续试多版文生视频 |'
s=s.replace(key,key+'''
| 12 Turbo 8步首帧有声视频 | 换首帧图，改动作和声音。对应 02 |
| 13 Turbo 8步首尾帧有声视频 | 换首、尾两图，描述过渡。对应 03 |
| 14 Turbo 8步三镜头有声短片 | 填共同场景与三行分镜，自动生成一条 15 秒短片。对应 09 |''')
def job(i):return json.loads((root/f'logs/comfy/accept-h3/{i}.acceptance.json').read_text())
def link(i):
    d=job(i)
    return f"[{i} 有声样片](../../{Path(d['folder']).relative_to(root)}/h3-vscode.mp4)"
s=s.replace('<!-- endfasth3 -->','''<!-- endfasth3 -->

### 12–14 Turbo 8 步

有一张图选 12，有首尾两张图选 13，从文字做三镜短片选 14。图像建议使用 1344 × 768。三份模板都自动加载 FL2VA 与 LightX2V Turbo v1.2 适配器，固定 8 步、24 fps 和原生声音。只把旧版的步数降为 8 不会加载适配器。当前环境的 FastH3 V2 仅声明支持纯文本输入，11 继续用于纯文本预览。

14 的提示词格式与 09 一致。日常保留镜头复用，改动某一镜的动态提示后，输入画面和参数未变的其他镜头可复用。8 步和 50 步的镜头分开缓存。12、13、14 可以连续使用同一个 H3 后端，切回普通版或 11 会重新加载。先用加速版看片，需要对比细节时将同样的输入和种子放到对应原版。

'''+ ' · '.join(link(i) for i in (12,13,14)) + f'''

这组样片中，12 含首次启动耗时 {job(12)["elapsed_seconds"]:.1f} 秒。13 和 14 连续运行，分别为 {job(13)["elapsed_seconds"]:.1f} 秒、{job(14)["elapsed_seconds"]:.1f} 秒。不同场景和加载状态会影响耗时。

[离线同步对比](../../outputs/h3/experiments/turbo-20261214/compare.html) · [分镜测量记录](../../outputs/h3/experiments/turbo-20261214/README.md) · [上游 Turbo 说明](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/MiniMaxAI/MiniMax-H3.md#turbo-lora)
''')
assert s.count('| 14 Turbo')==1 and '### 12–14' in s
doc.write_text(s)
