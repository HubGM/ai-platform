from pathlib import Path
root=Path(__file__).resolve().parents[3]
folder=root/'docs/h3'
out=root/'outputs/h3/experiments/dual-20261215'
for file in ['README.md','review.html','gpu.csv','measurements.json']:
    assert (out/file).stat().st_size>0
for file in ['PLAN.md','index.html']:
    path=folder/file
    s=path.read_text().replace('双卡已实测工作流 22 的 30 秒三机位短片','双卡已实测工作流 20、21 的连续镜头和 22 的三机位短片')
    s=s.replace('20、21 的长镜头仍以四卡结果为准。','仅分配 GPU 8、9 时请使用 pair89 模式。长镜头首次启动前可手动预读 Ref2VA，详见 ComfyUI 使用指南。')
    path.write_text(s)
p=folder/'COMFYUI.md'
s=p.read_text().replace('20、21 的连续生成用四卡验证，双卡验证范围是 22。','20、21 的连续生成和 22 的三机位短片均已用 8、9 双卡实测。')
if '<!-- dual-pair -->' not in s:
    section="""<!-- dual-pair -->
### 双卡长镜头和预读

[双卡样片与耗时对照](../../outputs/h3/experiments/dual-20261215/README.md) · [30 秒与 60 秒离线回看](../../outputs/h3/experiments/dual-20261215/review.html)

1. 在项目目录运行 `bin/h3-comfy status`。已显示 `pair89` 时，直接按 W 打开 20 或 21。只在服务停止时执行 `bin/h3-comfy start pair89`。需要换组时先等队列清空，再停止个人服务。
2. **可选预读**　在等待分配显卡时执行 `bin/h3-preload Ref2VA --status`，检查权重文件的缓存量。缓存较少时运行 `bin/h3-preload Ref2VA`。预读用机械盘和可回收的内存缓存，不申请显卡，也不启动推理。若其他实验正在大量读盘，可以跳过这步。可随时按 Ctrl+C 停止预读。只运行工作流 22 时将模型名改为 `FL2VA`。
3. 预读结束后尽快提交。实测第一次预读后启动到采样约 12 分钟，运行完 30 秒样片、释放显存后立即重启约 2 分钟。共享缓存有波动。尽量连续使用同一分区和适配器，例如先 20 再 21，避免切换模型导致重载。空闲约 10 分钟后自动卸载。长镜头每段需要一定时间，不要重复提交。
4. `bin/h3-long-status` 查看本次 20、21 双卡验证任务记录和成片路径。自己的日常任务请查看 ComfyUI 队列和历史记录。

"""
    marker='<!-- storyboard -->'
    assert marker in s
    s=s.replace(marker,section+marker)
p.write_text(s)
