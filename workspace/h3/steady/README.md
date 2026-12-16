# H3 四卡构图与窗口对照

使用说明见 [ComfyUI 指南](../../../docs/h3/COMFYUI.md)，样片和计时见 [实验记录](../../../outputs/h3/experiments/steady-20261215/README.md)。项目根目录位于数据盘。下列命令从 ai-platform 执行，仅读取已有成片，生成分析文件，无需启动推理。

```bash
umask 077
python3 -B workspace/h3/steady/check_templates.py
envs/comfyui/bin/python -B workspace/h3/steady/stats.py 20 21 23 24 25
envs/comfyui/bin/python -B workspace/h3/steady/track.py 23 24
python3 -B workspace/h3/steady/build.py
bash workspace/h3/steady/test_view.sh
```

- ComfyUI 加载 workspace/comfy/ComfyUI-0.48.0/custom_nodes/h3_storyboard。此处保存三份同名 Python 文件供核对。before 记录改动前的文件。
- 工作流 JSON 位于 workspace/comfy/user/default/workflows。23、24 用 H3SingleView，25 用 H3ShortOverlap。20、21 的默认窗口和 22 的三图剪辑保持原样。check_templates.py 会比较本次暂存版本和服务端模板，手工修改模板后差异会触发断言。
- 原始计时、采样和浏览器播放记录位于 logs/h3/longform。只改提示词的 39 帧对照组在 logs/h3/steady/prompt-only，早期内部编号 23 只用于该目录。正式发布的 23 为单机位模板。回看页面用 prompt 标记前者。分析时不要混用两次记录。
- review.sh 和 validate.py 用于本轮验收，需要仍能在个人服务中读取对应作业。单机位验收会检查 23 三段全新、24 前三段命中缓存，其他实验请按实际请求数与缓存策略设置检查条件。
- 角色、服饰和人脸的一致性需要另选对应的验证素材。这里的颜色统计只对当前黄色纸船有意义。

一次性生成与部署脚本保存在 before/one-off 供查阅，依赖当时的目录状态。当前版本已部署。
