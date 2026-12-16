# 本地中文故事拆镜

[工作流说明](../../../docs/h3/COMFYUI.md) · [雾散时验收](../../../outputs/h3/experiments/director-20261215/README.md)

本次没有新安装依赖或下载权重。文本规划使用 workspace/storyboard/director_worker.py，通过受限子进程加载本机 Klein 的 Qwen3 文本模型。三个发布快照 story.py、director.py 和 __init__.py 对应 workspace/comfy/ComfyUI-0.48.0/custom_nodes/h3_storyboard 的同名文件。规划缓存使用请求和工作进程源码哈希。修改外观、故事或场数会重新规划。改变图片种子仅影响分镜与下游视频。

bin/h3-story 会读取分镜目录里的 direction.json，将连接到视频节点的文本解析成可编辑控件。使用 --editor 时依赖这里的 make_editor.py 和 editor.html。不要移动这两个文件。分镜图、角色图和视频原片缓存用于复用和结果审计。

在 ai-platform 根目录下可通过以下命令复验，不提交生成任务。

~~~bash
python3 -B workspace/h3/director/test_plan.py
python3 -B workspace/h3/director/validate_graph.py
python3 -B workspace/h3/director/boards.py 32c 33
bash workspace/h3/director/test_editor.sh
envs/comfyui/bin/python -B workspace/h3/director/audit.py
~~~

32、32b 为两轮试验，32c 是最终发布的 32 样片。33 从最终分镜缓存生成视频。33scene 是从编辑页导出后加载到 ComfyUI 的第二场，使用已校验的镜头缓存。测试前的节点和文档保存在 before。before/one-off 依赖部署时的目录与状态，仅供查阅。
