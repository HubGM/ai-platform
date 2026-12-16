from pathlib import Path
root=Path.cwd()
source=(root/'workspace/h3/director/before/COMFYUI.md').read_text()
dest=root/'docs/h3/COMFYUI.md'
assert dest.read_text()==source or '<!-- director -->' in dest.read_text()
row=next(line for line in source.splitlines() if line.startswith('| 31 H3'))
s=source.replace('提供 31 份模板','提供 33 份模板').replace(row,row+'''
| 32 H3 中文故事自动拆镜 | 读故事，写出镜头表并画分镜。建议先用它检查剧情 |
| 33 H3 故事直出有声短片 | 从故事直接生成 15–60 秒视频，可先试第一场 |''')
section="""<!-- director -->
### 32、33　从中文故事开始

[样片与验收](../../outputs/h3/experiments/director-20261215/README.md) · [下载本次分镜编辑页](../../outputs/h3/comfyui/storyboards/minute-a177f6355ba1/editor.html) · [编辑页截图](../../outputs/h3/experiments/director-20261215/editor.png)

**先排镜头**　在画布空白处按 W，打开 32。选择同一位虚构成年角色的主图和侧面图。只有主图时断开第二角度连线。更换角色时记得更新两张图、角色名和固定外观。输入中文故事并选 1–4 场，点一次运行。每场 3 镜、每镜 5 秒。先检查镜头表和图片，尤其是人物、关键道具和时间顺序。

**控制剧情顺序**　输入一整段故事时，本地 Qwen3 根据场数划分镜头。也可以每行明确写一场。非空行数等于场数且多于一场时，逐场独立规划，后一场的道具不会写进前一场的规划输入。每行都写清地点和人物，避免只写“她接着走”。分镜程序可读中文。关键物体容易画错时可在括号里补上英文说明。下面的例子选两场。

> 清晨，灯塔外的木栈桥上，女守塔人独自迎着海风，围巾轻轻飘动。她听到一声汽笛，转头望向右侧。她望向白茫茫的海面，神情专注。
>
> 清晨，女守塔人站在海边木栈桥左侧。雾气散开，一艘白色小帆船张着鲜红的三角帆（a small white sailboat with a bright red triangular sail），出现在海湾右边。她看见那片红帆，露出安心的微笑。

**直接生成**　33 可独立使用。32 中的修改不会自动复制到 33。两边的文本、图片、角色名、场数、分镜种子一致时可以复用分镜。默认独立首帧直切。仅第一场选项限制视频长度，仍会为所有场次准备分镜。分镜种子控制图片，视频种子控制视频。相同剧本与固定外观复用已校验的镜头表。改演员、场数或故事后请先核对新表。

**逐镜修改**　32 或 33 运行完成后，在镜头表首行找到分镜编号。以下示例在服务器上导出一个离线 HTML 文件。把编号换成本次任务的编号。

```bash
cd /lfs1/users/chyan/ai-platform
bin/h3-story --export minute-a177f6355ba1 --editor
```

下载输出的 editor.html，用本机浏览器打开。可以逐镜修改动作和环境音，或展开修改首帧画面。每个框只写一行，不含竖线。编辑页显示原来的图片，修改后点右上角导出工作流。可以选全部场次或单独一场，单场保留对应的种子。离开页面前请导出。本地编辑不会启动 GPU。

把导出的 JSON 拖入同一台服务器的 ComfyUI，确认后运行。这里使用已拆好的分镜和动作，不再调用语言模型。只改某一镜的动作，其他独立首帧镜头可复用。改一幅首帧提示会重画这一场的三幅图。单独重拍一场后，可按 31 的方法用 bin/h3-recut 替换原片中的对应场次。

**资源与限制**　新规划和新分镜依次用 GPU 8，进程退出后才启动 H3。请确认资源可用。当前样例使用 GPU 5、8、6、9 生成视频。故事、角色图和镜头表保存在个人项目数据盘。只验证了单角色、无对白短片，自动拆场偶尔会让道具提前出现，音效提示也需要试听确认。
<!-- end-director -->

"""
dest.write_text(s.replace('<!-- dual-pair -->',section+'<!-- dual-pair -->'))
