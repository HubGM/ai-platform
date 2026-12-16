from pathlib import Path
import re
root=Path(__file__).resolve().parents[3]
p=root/'docs/h3/COMFYUI.md'
published=sorted((root/'workspace/comfy/user/default/workflows').glob('*.json'))
for k in ['23','24']:
    assert any(x.name.startswith(k+' ') for x in published)
speed=any(x.name.startswith('25 ') for x in published)
s=p.read_text()
s=re.sub('提供 [0-9]+ 份模板',f'提供 {len(published)} 份模板',s)
s=re.sub(r'^\| 2[345] H3 .*?\|\n','',s,flags=re.M)
s=re.sub(r'<!-- steady -->.*?<!-- end-steady -->\n\n','',s,flags=re.S)
row=next(x for x in s.splitlines() if x.startswith('| 22 H3'))
s=s.replace(row,row+'''
| 23 H3 30秒单机位有声视频 | 同一张图约束三段的首尾，适合保持主体位置 |
| 24 H3 60秒单机位有声视频 | 同一构图延续六段，支持复用 23 的前三段 |'''+('''
| 25 H3 短重叠有声长镜头 | 30 秒原生续接预览，22 帧重叠，运动范围较大 |''' if speed else ''))
section="""<!-- steady -->
### 23、24　同一机位保持主体位置

[四卡构图与速度实测](../../outputs/h3/experiments/steady-20261215/README.md) · [新旧版本同步回看](../../outputs/h3/experiments/steady-20261215/review.html)

- 在 23 换一张横向参考图，建议主体完整、四周有留白。共同场景写清主体、光线、环境声。每行安排 10 秒内能在原位完成的动作，如水波掠过、树影晃动。30 秒使用前 3 行，60 秒使用全部 6 行。
- 先生成 30 秒。扩到 60 秒时，在同一节点改时长或打开 24，保持图片、种子、共同场景、前 3 行相同，打开 `reuse`。只改一行可以重做对应片段。查看成片目录的 `shots.json` 核对 `reused`。未命中缓存的每段会单独生成。
- 这两个模板用 FL2VA FrameTurbo4 将同一幅图作为每段首尾，画面和声音交叉淡化 125 毫秒。适合小幅、往复动作。每到十秒边界可能回到初始姿态，持续走动、运镜或整段对白建议优先用 20、21。切换视角可选 22。
"""
if speed:
    section+="""
### 25　缩短长镜头的重叠区

从 30 秒开始，写一行贯穿全片的提示词或 6 行连续动作，配合环境声。25 使用 Ref2VA RefTurbo4，窗口 141 帧，重叠 22 帧。20、21 保留原有的 158 帧窗口和 39 帧重叠。25 仍按每段 119 帧推进，但可见的分段接点会提前约 0.71 秒。若需要固定构图，选 23、24。25 仅在四卡上验证过 30 秒。
"""
section+="""
本组实测使用 GPU 5、8、6、9。运行 `bin/h3-comfy status` 确认分组。已分配以上四卡且服务已停止时，执行 `bin/h3-comfy start numa1`。换组先等队列清空。23、24 使用 FL2VA，20、21 使用 Ref2VA，集中运行同一模型可以减少重复加载。

<!-- end-steady -->

"""
assert '<!-- dual-pair -->' in s
p.write_text(s.replace('<!-- dual-pair -->',section+'<!-- dual-pair -->'))
