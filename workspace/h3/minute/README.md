# 一张角色图与多场景工作流

- [工作流使用指南](../../../docs/h3/COMFYUI.md) 包含 28、29 的输入示例和资源要求。
- [《雾里的归船》验收](../../../outputs/h3/experiments/minute-20261215/README.md) 记录样片、计时、接点和缓存测试。
- ComfyUI 实际加载 workspace/comfy/ComfyUI-0.48.0/custom_nodes/h3_storyboard/story.py。这里的 story.py 与发布版本保持一致。
- 分镜进程由 workspace/storyboard/minute_worker.py 在隔离的 storyboard 环境运行。它会在启动前检查 GPU 8 的占用与模型清单。四场可以在同一进程中完成。
- 角色图存放在 workspace/comfy/input，文件名由 role、角色名与图像哈希前缀组成。分镜缓存按角色名和母图完整哈希隔离。每场缓存键包含角色参考、分镜脚本、种子和生成器代码哈希。重排场次会改变逐场种子。
- 29 沿用 27 的单镜缓存。每一镜独立校验。任意输入图、种子或提示词变化会更新涉及的镜头。首尾衔接意味着改动一幅图可能影响两个镜头。更改 FrameFour 的采样逻辑时也要更新 cast.py 的缓存版本号。
- 角色库可用 bin/h3-story 浏览。导出工具只写项目数据盘中分镜记录内的 film-workflow.json，不替换已修改的文件。
- 运行数据与 ComfyUI 历史分开保存。重新分析本次基准需要保留原片缓存、分镜、成片与日志。

在 ai-platform 根目录运行以下命令可复核已有结果，不会提交推理。

```bash
umask 077
python3 -B workspace/h3/minute/check_logic.py
python3 -B workspace/h3/minute/verify_variants.py
bash workspace/h3/minute/verify.sh
python3 -B workspace/h3/minute/report.py
```

`before/one-off` 中的首次部署与测试脚本依赖当时的目录状态，仅供查阅。
