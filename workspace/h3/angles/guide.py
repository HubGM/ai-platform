from pathlib import Path
import json
root=Path.cwd()
p=root/'docs/h3/COMFYUI.md'
s=p.read_text()
before=(root/'workspace/h3/angles/before/COMFYUI.md').read_text()
assert s==before or '<!-- angles -->' in s
clip=Path(json.loads((root/'logs/comfy/accept-h3/31.acceptance.json').read_text())['folder'])
row=next(x for x in before.splitlines() if x.startswith('| 29 H3'))
s=before.replace('提供 29 份模板','提供 31 份模板').replace(row,row+"""
| 30 H3 双图角色分镜 | 主图加同角色侧面图。先比较不同种子，选好再拍 |
| 31 H3 多角度动作短片 | 每场 15 秒，默认用独立首帧直切，适合全身、细节与面部之间换机位 |""")
section="""<!-- angles -->
### 30、31　多角度参考与动作剪辑

[旋梯实验记录与样片](../../outputs/h3/experiments/angles-20261215/README.md) · [直接载入第三组候选](../../outputs/h3/comfyui/storyboards/minute-5de7b0e33994/film-scene-3.json)

**先试 30**　左上放角色主图，左下放同一角色另一角度的照片。换角色时两张图都要换。只有一张图就断开 `profile` 连线，或用 28。两张图不可完全相同。双图只参与 Klein 分镜生成，H3 使用生成的分镜作为首帧。每场第一张参考两张角色图，后两张还参考该场第一张。建议先检查手脚、服装、朝向和楼梯位置。

**再拍 31**　工作流之间不会自动传递修改。保持图片、角色名、描述、分镜和种子一致，或直接导出所选分镜。每行一场，共 1–4 行。用 `|` 隔开三个静态构图，在视频节点写对应的三段动作和声音。双图例子使用全身登梯、脚步特写和面部近景，默认「独立首帧」直切，音频交叉淡化 125 毫秒。同场缓慢运镜可选「首尾衔接」。先检查「仅第一场」，再切到「全部场次」。换参考图会重画分镜，只改动作可以复用已校验的分镜。

**批量选一组**　30 中把同一行分镜重复 2–4 行。每组的起始种子比上一组加 3。下面从本次三组候选中导出第三组，保留原种子。把输出 JSON 拖到 ComfyUI 画布上，核对动作和声音后再运行。自定义分镜默认提供通用运镜提示词。

```bash
cd /lfs1/users/chyan/ai-platform
bin/h3-story
bin/h3-story --export minute-5de7b0e33994 --scene 3
```

**只替换一场**　以下示例把原片的第 2 场换成新拍的 15 秒，保留其余场次。输入是 `outputs/h3/comfyui` 下的成片目录名。工具在 CPU 上重新编码并生成新目录和 `edit.json`，不修改原片。只支持本项目每场 15 秒的 1344 × 768、24 fps、48 kHz 双声道短片。

```bash
cd /lfs1/users/chyan/ai-platform
bin/h3-recut 20261215T161710Z-fface6d3 CLIP_ID --scene 2
```

<!-- end-angles -->

"""
p.write_text(s.replace('<!-- dual-pair -->',section.replace('CLIP_ID',clip.name)+'<!-- dual-pair -->'))
