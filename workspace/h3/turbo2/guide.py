from ready import *
path=root/'docs/h3/COMFYUI.md'
s=path.read_text()
if '### 15–19' not in s:
    s=s.replace('提供 14 份模板','提供 19 份模板')
    key='对应 09 |'
    assert s.count(key)==1
    s=s.replace(key,key+'''
| 15 Turbo 参考图有声视频 | 参考一张图生成新画面，可在 8 步与 4 步间切换 |
| 16 Turbo 双图参考有声视频 | 两张图分别提供场景和主体。建议从 8 步开始 |
| 17 Turbo 参考视频与音频 | 接入画面和独立声音，用 lock_source 保留音轨节奏 |
| 18 Turbo 4步首帧有声视频 | 固定首帧，快速试动作。8 步版对应 12 |
| 19 Turbo 4步首尾帧有声视频 | 约束首尾两张图，快速试过渡。8 步版对应 13 |''')
    key='<!-- storyboard -->'
    assert s.count(key)==1
    s=s.replace(key,'''### 15–19 参考素材与 4 步预览

- 希望沿用图片里的物体、场景或质感时，开 15 或 16。上传素材后在提示词里说明图 1 和图 2 各提供什么，主体应在哪里、如何运动。需要开头尽量贴合输入图时用 18，需要指定结尾时用 19。
- 15–17 默认 8 步。点中间节点的 `preset` 即可切到 4 步，适配器及采样参数自动匹配。相同档位可连续使用。换档、切换参考模式与首帧模式，都会重新加载后端。建议一次多试几个镜头再换档。
- 17 用无声视频配一个独立音频文件。保持 `audio_mode` 为 `lock_source` 并连接 `audio_1`。希望模型生成新声音时，断开音频并选择 `native`。示例均请求 5 秒，成片实际为 124 帧、24 fps。声音偏小时先看 `h3-vscode.mp4`。
- 双图样片的 4 步版中途移向风铃，陶碗离开画面。8 步版能更久保留两件物体，但风铃上缘有裁切。需要双主体固定构图时，建议用 8 步检查构图，必要时与 05 的 50 步版对照。

[下载 8 步和 4 步有声对比页](../../outputs/h3/experiments/turbo2-20261214/compare.html) · [五组计时与十条样片](../../outputs/h3/experiments/turbo2-20261214/README.md)

'''+key)
    path.write_text(s)
