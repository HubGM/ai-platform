from pathlib import Path
root=Path(__file__).resolve().parents[3]
p=root/'docs/h3/COMFYUI.md'
s=p.read_text()
fixed=any((root/'workspace/comfy/user/default/workflows').glob('22 H3 *.json'))
if '| 22 H3' not in s:
    if '| 20 H3' in s:
        s=s.replace('提供 21 份模板','提供 19 份模板')
        s='\n'.join(x for x in s.split('\n') if not x.startswith(('| 20 H3','| 21 H3')))
        s=s[:s.index('### 20–21　怎样拍')]+s[s.index('<!-- storyboard -->'):]
    s=s.replace('提供 19 份模板','提供 22 份模板')
    row=next(r for r in s.splitlines() if r.startswith('| 19 Turbo'))
    s=s.replace(row,row+'''
| 20 H3 30秒连续有声视频 | 一张参考图，6 段动作和声音，连续生成 30 秒 |
| 21 H3 60秒连续有声视频 | 一张参考图，12 段动作和声音，连续生成 60 秒 |
| 22 H3 三机位有声短片 | 三张机位图，分镜拍摄 30 或 60 秒，支持复用单镜 |''')
    section="""### 20–22　怎样拍 30 秒和 60 秒

**想让画面一直运动**　先试 20。换一张参考图，在共同场景里写清主体、环境、光线和持续的背景声。在脚本里写 6 行，每行安排一个动作和声音变化。用 21 时写 12 行。也可以只写一行，让同一条指令贯穿全片。两者都用 Ref2VA 和 RefTurbo4，一次请求分段续接。每段沿用前段的部分画面与声音信息，分段时间见 `continuation.json`。不要按每行恰好 5 秒安排对白。纸船测试出现了主体漂出画面的情况，参考图无法保证主体始终在场。

**只有 GPU 8、9 可用时**　22 使用现成机位图，不需要另外启动 Klein。在服务器项目目录运行 `bin/h3-comfy status`，确认显示 `pair89`。服务已停止时用 `bin/h3-comfy start pair89` 启动。切换组前先等队列清空，再依次执行 `bin/h3-comfy stop` 和对应的启动命令。省略组名时仍默认四卡 `numa1`。07、08、09、14 的 Klein 分镜节点另用 GPU 7 或 2，只有 8、9 时请勿运行这些节点。20、21 的连续生成用四卡验证，双卡验证范围是 22。

**想让主体更稳定**　用 22。换掉 A、B、C 三张图片，尽量保持主体外观和光线一致。每个镜头用同一张图约束首尾，适合水面、风铃等局部往复运动。画面每 10 秒切一次，声音在切点交叉淡化 125 毫秒。它适合有剪辑的短片，镜内动作可能回到起点。

1. 先选 30 秒。写 3 行或直接保留 6 行，前 3 行依次对应 A、B、C。
2. 满意后选 60 秒，写满 6 行。后 3 行再次用 A、B、C，可以安排新的动作。保持共同场景、种子、图片和前 3 行不变，打开 `reuse`，可直接复用前三镜。重做某一镜时单独修改对应行。
3. 查看 `shots.json` 的 `reused` 和 `sha256` 确认实际复用结果。独立测速时关掉 `reuse`，比较同等冷启动条件，并确认引擎日志确实有新请求。

三份模板都输出 1344 × 768、24 fps。到 `outputs/h3/comfyui/<运行编号>/` 查看 `h3.mp4`，VS Code 播放优先选 `h3-vscode.mp4`。20、21 额外保留未裁尾的 `h3-native.mp4`。22 的独立镜头缓存在 `cache/storyboard/fixed-10s/`。冷启动读盘较慢，队列已有任务时请勿重复提交。

[四条样片与测试数据](../../outputs/h3/experiments/longform-20261214/README.md) · [连续镜头离线回看](../../outputs/h3/experiments/longform-20261214/review.html) · [三机位离线回看](../../outputs/h3/experiments/longform-20261214/fixed.html)

"""
    if not fixed:
        s=s.replace('提供 22 份模板','提供 21 份模板')
        s='\n'.join(x for x in s.split('\n') if not x.startswith('| 22 H3'))
        section=section[:section.index('**只有 GPU 8、9 可用时**')].replace('20–22','20–21')
        section+='两份模板输出 1344 × 768、24 fps。视频保存在 `outputs/h3/comfyui/<运行编号>/`，VS Code 优先打开 `h3-vscode.mp4`。\n\n[实测数据](../../outputs/h3/experiments/longform-20261214/README.md) · [连续镜头离线回看](../../outputs/h3/experiments/longform-20261214/review.html)\n\n'
    s=s.replace('<!-- storyboard -->',section+'<!-- storyboard -->')
    p.write_text(s)
