# 人物三镜工作流

[操作指南](../../../docs/h3/COMFYUI.md) · [《晨雾灯塔》对照实验](../../../outputs/h3/experiments/cast-20261215/README.md)

ComfyUI 加载 workspace/comfy/ComfyUI-0.48.0/custom_nodes/h3_storyboard/cast.py。当前目录的 cast.py 是发布版本副本。发布模板在 workspace/comfy/user/default/workflows 中，输入图按内容哈希保存在 workspace/comfy/input。

26 首次生成时使用淡化。26cut 用同一工作流及相同原片验证改进后的直切逻辑。27 为首尾衔接，采用 4 帧画面淡化。两种模式的声音都采用 125 毫秒交叉淡化。原片缓存位于 cache/storyboard/camera-5s。更改 FrameFour 的采样方式时应同时更新缓存版本。

从项目根目录离线复核本次数据，保留原片缓存、日志及已生成成片。下列命令不会向服务提交推理请求。

```bash
umask 077
bash workspace/h3/cast/verify.sh
python3 -B workspace/h3/cast/report.py
```

before 保存发布前的版本和依赖当时目录结构的一次性操作记录。重新创作请使用 ComfyUI 里的 26 和 27。
