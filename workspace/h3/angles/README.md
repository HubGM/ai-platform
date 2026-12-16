# 多角度角色与局部重剪

[样片与实验数据](../../../outputs/h3/experiments/angles-20261215/README.md) · [操作说明](../../../docs/h3/COMFYUI.md)

- 在 ai-platform 根目录执行 bin/h3-story，按分镜编号和场序号导出。bin/h3-recut 读取成片目录名并在数据盘写入新目录。
- 当前部署的 story.py 位于 workspace/comfy/ComfyUI-0.48.0/custom_nodes/h3_storyboard，minute_worker.py 位于 workspace/storyboard。此目录的两份同名文件保存发布快照。单图推理路径兼容上一版缓存，双图新增 profile 哈希和生成器版本。
- 最终模板 30 对应验收任务 30final。早期 30 与 30single 用于第一轮对照，30b 与 30bsingle 用于第二轮对照，30c 是三组候选。31 对应重拍。原模板 28、29 均保留。
- 在项目根目录运行 python3 -B workspace/h3/angles/test_cache.py 和 python3 -B workspace/h3/angles/validate_graph.py 可校验缓存和浏览器导出。envs/comfyui/bin/python -B workspace/h3/angles/audit.py 可核验媒体，缺少 edit-path.txt 时会重剪一次。保留历史记录、原片缓存与日志。
- before 中保留更新前的文件。one-off 为当次调试和部署脚本，依赖当时状态及目录，仅供查阅。
