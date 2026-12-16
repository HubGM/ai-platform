from pathlib import Path
import json,re
from markdown_it import MarkdownIt
root=Path(__file__).resolve().parents[2]
folder=root/'docs/h3'
log=root/'logs/storyboard'
guide=folder/'COMFYUI.md'
s=guide.read_text().replace('提供六份模板','提供八份模板')
s=re.sub('(04 到 06 使用 Ref2VA。)(?:07 只使用 Klein，08(?: 和 09)? 依次运行 Klein 与 FL2VA。)*', '04 到 06 使用 Ref2VA。07 只使用 Klein，08 和 09 依次运行 Klein 与 FL2VA。', s)
if '| 07 Klein' not in s:
    s=s.replace('保留声音节奏 |','''保留声音节奏 |
| 07 Klein 文生图与分镜 | 只写第一个提示词可出单张图，保留另外两段可出三张相互关联的分镜图。后两张都参考第一张 |
| 08 Klein 首尾帧到 H3 有声视频 | 生成两张关键帧，再自动送进 FL2VA 生成有声视频。中间提示词默认留空 |''')
s=re.sub('<!-- storyboard -->.*?<!-- endboard -->\\n\\n','',s,flags=re.S)
block=['''<!-- storyboard -->
### 从文字到有声镜头

1. 先用 07 调整首张图。上方 `scene` 写主体、环境、构图和光线，`next_scene`、`final_scene` 各写一幅变化。只填第一栏就只生成一张。种子固定，后续图片的种子按生成顺序加一。
2. 08 使用第一张与最后一张作为首尾帧。第一栏定场景，第三栏写结束时的变化。中间栏如有内容会额外生成一张预览图，不参与 08 的视频约束。H3 提示词写运动、环境音与节奏，默认 5 秒、24 fps、50 步。
3. 若已在 07 选出两张满意的图，直接把 PNG 放入 03 的首帧和尾帧即可，避免再跑图片模型。08 会从文字重新生成。07、08 都提供 1344×768、768×1344 和 1024×1024，默认横屏。

图片模型采用 [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) 蒸馏版，使用 BF16、4 步、引导系数 1。独立环境在 `envs/storyboard`，权重在 `models/FLUX.2-klein-4B`。根据实验室分配使用 GPU 7 或 GPU 2，发现占用会停止。单次图片进程退出后释放显存。08 使用已有的四卡 H3 服务，沿用其空闲回收设置。

分镜保存到 `outputs/h3/comfyui/storyboards/<运行编号>/`，同时保留提示词、种子、工作流、输出校验值及运行日志。08 的视频仍保存在 `outputs/h3/comfyui/<运行编号>/`。在项目根目录执行 `bin/storyboard-status` 可查看权重和初次验证状态。''']
block.append('')
for i in ('07','08'):
    p=log/(i+'.json')
    if p.exists():
        d=json.loads(p.read_text())
        path=Path(d['folder']).relative_to(root)
        line=f"- [{i} 分镜预览](../../{path}/board.jpg) · [参数记录](../../{path}/result.json)"
        if 'video' in d:
            line+=' · [有声成片](../../'+str(Path(d['video']).relative_to(root))+'/h3-vscode.mp4)'
        block.append(line)
    else:block.append('- '+i+' 尚未完成推理验证。')
if (log/'08.json').is_file() and 'video' in json.loads((log/'08.json').read_text()):
    clip=Path(json.loads((log/'08.json').read_text())['video'])
    validation=clip/'validation.json'
    if validation.exists():
        info=json.loads(validation.read_text())['clips']
        raw=info['h3.mp4']['levels']['LUFS']
        preview=info['h3-vscode.mp4']['levels']['LUFS']
        block.append(f"\n08 纸船样片的原声为 {raw} LUFS，预览版为 {preview} LUFS。两版画面相同，建议先听预览版。[查看检测记录](../../{validation.relative_to(root)})。")
block+=['<!-- endboard -->' ,'','']
s=s.replace('<!-- results -->','\n'.join(block)+'<!-- results -->')
guide.write_text(s)
header=(folder/'index.html').read_text().split('<header>')[0].replace('个人视频工作流与推理实验','ComfyUI 使用指南')
md=MarkdownIt('commonmark').enable('table')
html=md.render(s).replace('<h1>','<header><small>MiniMax H3 &nbsp; / &nbsp; 个人工作流</small><h1>').replace('</h1>','</h1></header>').replace('<table>','<figure><table>').replace('</table>','</table></figure>')
(folder/'COMFYUI.html').write_text(header+html+'<footer><a href="index.html">返回部署方案</a></footer></main></body></html>\n')
