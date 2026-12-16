from pathlib import Path
import json,re,runpy
root=Path(__file__).resolve().parents[2]
guide=root/'docs/h3/COMFYUI.md'
text=guide.read_text().replace('提供八份模板','提供九份模板').replace('08 依次运行','08 和 09 依次运行')
if '| 09 三镜头' not in text:
    text=text.replace('中间提示词默认留空 |','中间提示词默认留空 |\n| 09 三镜头有声短片 | 每行写一镜，生成三张关联分镜和三段原声镜头，按顺序剪成 15 秒 |')
text=re.sub('(?:01 到 06 和 08 )*每次运行在 `/lfs1','01 到 06 和 08 每次运行在 `/lfs1',text)
text=re.sub('<!-- film -->.*?<!-- endfilm -->\\n\\n','',text,flags=re.S)
block="""<!-- film -->
### 09 三镜头有声短片

打开 09，第一栏填主体外观、场景、色彩等共同特征。第二栏写三行，每行用半角或全角竖线分开静态画面和动态提示。先写第一张的构图，第二、三张写相对第一张的变化。模板里的中英文示例可以直接运行。

```text
水面近景，纸船在画面左侧 | 船缓缓向右漂，微风、远处鸟鸣
从正上方拍同一只纸船 | 一滴水落在船边，涟漪散开，清晰的一声水滴
回到与第一张相同的机位，船靠右 | 缓慢拉远，芦苇沙沙作响
```

- 点击一次「运行」。Klein 用 GPU 7 或 2 生成分镜，后两张参考第一张。每张图分别作为对应 H3 镜头的首帧。四卡按顺序生成三段原声视频，固定 1344×768、24 fps，默认每段 50 步。可以在项目根目录运行 `bin/h3-short-status` 查看已保存的镜头数。
- 调整单镜时保留种子、主体和分镜，只修改对应行竖线右边。默认 `reuse` 开启，每次仍重新出分镜，输入图片哈希和生成参数相同且原片通过校验时，跳过该镜头的 H3 推理。中途失败也可重跑。更新权重、环境或做基准测试时应关闭复用。
- 视频保存在 `outputs/h3/comfyui/shorts/<运行编号>/`，同编号分镜在 `outputs/h3/comfyui/storyboards/`。保留三段 `shot-01.mp4` 到 `shot-03.mp4` 原片和 `timeline.json`，其中包含种子、每镜耗时和复用情况。
- 每镜取前 120 帧，画面在第 5、10 秒直接切换。每段声音分别做响度调整和短淡入淡出。09 的 `h3.mp4` 为剪辑版，`h3-vscode.mp4` 为相同画面的 MP3 音轨预览版。点击节点上方的分镜缩略图可看图片，右侧节点查看最终视频。
- 当前按三行解析剧本，需自己写每镜动作。共用参考图有助于保留外观，独立生成的镜头仍可能有造型、方向或环境声差异。
"""
p=root/'logs/comfy/accept-h3/09.acceptance.json'
if p.exists():
    r=json.loads(p.read_text())
    f=Path(r['folder'])
    rel='../../'+str(f.relative_to(root))
    if (f/'paper-boat.html').exists():
        block+=f"\n[纸船离线播放页]({rel}/paper-boat.html) · [直接播放短片]({rel}/h3-vscode.mp4) · [检测记录]({rel}/validation.json)。首次端到端用时 {r['elapsed_seconds']:.1f} 秒。下载 HTML 文件后可以离线逐镜播放。\n"
text=text.replace('<!-- storyboard -->',block+'<!-- endfilm -->\n\n<!-- storyboard -->')
guide.write_text(text)
runpy.run_path(str(root/'workspace/storyboard/guide.py'))
