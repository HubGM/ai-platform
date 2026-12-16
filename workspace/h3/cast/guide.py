from pathlib import Path
import re
root=Path(__file__).resolve().parents[3]
p=root/'docs/h3/COMFYUI.md'
templates=list((root/'workspace/comfy/user/default/workflows').glob('*.json'))
assert all(any(f.name.startswith(k+' H3 人物三镜') for f in templates) for k in ('26','27'))
s=re.sub(r'提供 [0-9]+ 份模板',f'提供 {len(templates)} 份模板',p.read_text())
s=re.sub(r'^\| 2[67] H3 人物三镜 .*?\|\n','',s,flags=re.M)
s=re.sub('<!-- cast -->.*?<!-- end-cast -->\n\n','',s,flags=re.S)
row=next(x for x in s.splitlines() if x.startswith('| 25 H3'))
s=s.replace(row,row+'''
| 26 H3 人物三镜 · 独立首帧 | 三张图各自起镜，每镜 5 秒，动作自由度较高 |
| 27 H3 人物三镜 · 首尾衔接 | 第二、三张图兼作前一镜的尾帧，适合推近与拉远 |''')
section="""<!-- cast -->
### 26、27　人物三镜与运镜控制

[《晨雾灯塔》实测与原片](../../outputs/h3/experiments/cast-20261215/README.md) · [双片同步回看](../../outputs/h3/experiments/cast-20261215/review.html)

1. 在画布空白处按 W，打开 26 或 27。示例已附三张横向分镜图。直接运行只会调用 FL2VA 四步推理和 CPU 合成，无需启动分镜模型。
2. 换图时使用三张 1344 × 768 的单张横图。建议先定 A 的服装和光线，再用同一人物的 B、C 分镜，保持视线方向和环境一致。示例为 A 海港中景、B 面部近景、C 灯塔远景。
3. 共同场景写不变的人物、环境和声音。剧本恰好三行，各 5 秒。第一行写 A 如何推近到 B，第二行写 B 如何后拉到 C，第三行从 C 开始收尾。动作太多时先减少每行的动作数量。
4. 节点的 mode 可切换两种方式。26 每镜只给首帧，27 按 A → B、B → C、C 自由延续。在 5 秒和 10 秒处，26 直接切换画面，27 做 4 帧画面淡化。两版都使用 125 毫秒声音交叉淡化。角度跨度过大时，先调整 B 的角度和人物位置。首尾约束无法保证中间每一帧都不变形。
5. 打开 reuse 可以按镜头复用已校验原片。只改一行提示词会更新该镜。27 换掉 B 会影响前两镜。独立计时请关闭 reuse。若完全命中缓存，生成过程不需要显卡。成片目录的 shots.json 记录输入、种子、复用和缓存路径。

<!-- end-cast -->

"""
assert '<!-- dual-pair -->' in s
p.write_text(s.replace('<!-- dual-pair -->',section+'<!-- dual-pair -->'))
