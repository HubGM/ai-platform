"""Write the data-backed experiment record and link it from the local UI guide."""
from bench import ROOT,Path,read,sha,SOURCE,save,HLOG,os
import re,runpy
experiment=ROOT/'outputs/h3/experiments'/(ROOT/'logs/h3/steps/latest').read_text().strip()
m=read(experiment/'metrics.json')
x=m['mean']
cases=sorted(m['runs'],key=lambda r:(r['shot'],-r['steps']))
rows={r['case']:r for r in cases}
ref=read(SOURCE/'timeline.json')
previous=[sha(SOURCE/ref['shots'][i-1]['file'])==rows[f's{i}-50']['sha256'] for i in (1,2)]
lines=HLOG.read_text(errors='replace').splitlines()
pid=cases[0]['pid']
timing=[s for s in lines if f'APIServer pid={pid})' in s and ('Video sampling params:' in s or '[OmniTiming]' in s)]
(experiment/'engine.log').write_text('\n'.join(timing)+'\n')
doc=['# H3 首帧推理的步数对照','',
'建议先用 30 步做动态预览，20 步粗看运动方向，50 步作为终稿与科研对照。20 步的俯拍样本仍有水滴和涟漪，声音瞬态和画面细节有变化。','',
'[离线同步对比](compare.html) · [六次实测 CSV](summary.csv) · [服务日志摘录](engine.log) · [输入与任务编号](manifest.json)','',
'## 测量结果','',
'|采样步数|两镜平均工作流耗时|平均引擎耗时|加速比|节省时间|',
'|---:|---:|---:|---:|---:|']
for n in ('50','30','20'):
    r=x[n]
    doc.append(f"|{n}|{r['elapsed_s']:.1f} s|{r['engine_s']:.1f} s|{r['speedup']:.2f}×|{100*(1-r['elapsed_s']/x['50']['elapsed_s']):.1f}%|")
doc+=['','每格为两个镜头各测一次后取平均，样本不足以推断其他题材、种子、分辨率、并行度或 Ref2VA 的最佳设置。工作流时间来自 ComfyUI 的执行开始至成功事件，包含读图、生成、保存原片和制作有声预览。引擎时间来自同一后端的 OmniTiming。两者均不含单独的 4 步预热任务。','',
'|镜头|步数|工作流秒数|首帧 SSIM|原片 LUFS|单卡最高采样显存|镜头运动估计|文件|',
'|---|---:|---:|---:|---:|---:|---:|---|']
for r in cases:
    s=r['shot']
    label='低机位' if s==1 else '俯拍'
    movement=str(r['motion']['dx_pct'])+'% 画宽' if s==1 else str(r['motion']['turn_deg'])+'°'
    path=os.path.relpath(ROOT/r['output'],experiment)
    doc.append(f"|{label}|{r['steps']}|{r['elapsed_s']:.2f}|{r['first_ssim']:.3f}|{r['audio']['lufs']}|{r['gpu']['max_mib']/1024:.2f} GiB|{movement}|[原片]({path}/h3.mp4) · [预览]({path}/h3-vscode.mp4) · [工作流]({path}/workflow.json)|")
doc+=['','## 观察与限制','',
'低机位里，三档都保留了纸船向右漂移。俯拍里，三档的船身转角绝对值均约 40°。俯拍 50、30、20 步原音的最大均方根能量窗口分别始于 0.66、0.66、0.52 秒。这是 20 毫秒分窗的结果，无法据此推断精确声画偏差。对比页采用调整过响度的预览，原声对照请用上表原片。','',
'运动来自对 336×192 分析帧中最大的亮黄色连通区进行跟踪，取前后 6 帧中位值之差。低机位取水平质心，俯拍取主轴方向。指标只适用于这两段纸船素材。首帧 SSIM 只衡量输入图的保持程度。','',
'GPU 5、6、8、9 上的 nvidia-smi 读取间隔约 2.2 秒，显存列为采样最大值。低机位 50 步的采集进程重连，最长间隔为 %.1f 秒，未统计该条能耗。原推理一直运行，耗时从服务端独立获取。' % rows['s1-50']['gpu']['max_gap_s'],'',
'## 复现','',
'模型为本地 MiniMax-H3 FL2VA BF16。NUMA 1，CUDA 顺序 5、8、6、9，TP 2、USP 2，CUDNN_ATTN，默认 NCCL。固定 1344×768、24 fps、5 秒请求，均输出 124 帧，原生音频。俯拍固定种子 121309，依次测 50、30、20 步。低机位种子 121308，按反序测量。同镜头的 API 输入仅采样步数变化，六条均有独立任务号。','',
f"两条 50 步原片中，{sum(previous)} 条与之前的《纸船》对应原片 SHA-256 完全相同。",'',
'在 ComfyUI 的「10 H3 首帧快速预览 30步」可复现俯拍 30 步。要复现全组，确认四卡空闲、个人 ComfyUI 已启动且 H3 空闲回收后，在项目根目录下的 tmux 长会话运行以下命令。会新建一个实验目录，并在历史中新增 1 条预热和 6 条正式任务。','',
'```bash','python3 -Bu workspace/h3/steps/bench.py && envs/comfyui/bin/python -B workspace/h3/steps/measure.py && python3 -B workspace/h3/steps/report.py','```','']
(experiment/'README.md').write_text('\n'.join(doc))
guide=ROOT/'docs/h3/COMFYUI.md'
g=guide.read_text().replace('提供九份模板','提供十份模板')
if '| 10 H3' not in g:
    line=next(s for s in g.splitlines() if s.startswith('| 09 三镜头'))
    g=g.replace(line,line+'\n| 10 H3 首帧快速预览 30步 | 首帧加提示词，先用 30 步预览，再决定是否用 50 步重新生成 |')
link=os.path.relpath(experiment,guide.parent)
g=re.sub(r'<!-- stepcompare -->.*?<!-- endstepcompare -->\n\n','',g,flags=re.S)
extra=f'''<!-- stepcompare -->
### 10 首帧快速预览

在「首帧」节点换图，修改动作和声音提示词。选中「预览 30 步」节点的 `num_inference_steps` 可切到 20 或 50 步。保留相同的输入和种子便于对照。使用 09 时，调整「H3 逐镜生成」节点的 `steps`，做计时实验时关闭 `reuse`。

[纸船步数实测](%s/README.md) · [三档同步播放](%s/compare.html) · [实验数据](%s/summary.csv)。离线页下载到本机后用浏览器打开。耗时对应已预热的 H3，冷启动会额外加载模型。
<!-- endstepcompare -->

''' % (link,link,link)
g=g.replace('<!-- results -->',extra+'<!-- results -->')
guide.write_text(g)
runpy.run_path(str(ROOT/'workspace/storyboard/guide.py'))
print('SHA256 matches',previous)
