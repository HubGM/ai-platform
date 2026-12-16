from ready import *
import csv,base64
here=Path(__file__).resolve().parent
out=root/'outputs/h3/experiments/turbo2-20261214'
out.mkdir(exist_ok=True)
rows=[];cases=[];lines=[]
pairs=[('16','16q','双图参考','看陶碗和风铃是否同时出现，观察蓝色纸签、铃舌以及水面细节。'),('15','15q','单图参考','观察镜头推进和水滴动作。首个任务包含模型加载。'),('17','17q','视频与音频','对照水面与风铃动作，单独切换音轨听铃声。'),('12b','18','首帧','只有起点固定。留意叶尖水滴与涟漪的先后关系。'),('13b','19','首尾帧','首尾两帧均已指定，注意两帧之间是否连续。')]
def load(i):return json.loads((log/f'{i}.checked.json').read_text())
for a,b,title,hint in pairs:
    left,right=load(a),load(b)
    for key in ['prompt','seed','sources']:assert left[key]==right[key]
    assert [left['steps'],right['steps']]==[8,4]
    assert left['cold']==right['cold']
    clips=[]
    for item in [left,right]:
        i=item['index']
        code={'12b':'12','13b':'13'}.get(i,i.rstrip('q'))
        preview=Path(item['folder'])/'h3-vscode.mp4'
        assert preview.is_file()
        life='含启动' if item['cold'] else '模型已加载'
        rows.append([code,title,item['steps'],item['seed'],life,item['elapsed'],item['engine'],item['lufs'],preview.relative_to(root)])
        clips.append(dict(label=f"{code}　{title} · {item['steps']} 步",time=item['elapsed'],src=base64.b64encode(preview.read_bytes()).decode()))
    extra=''
    if 'sound' in left:
        extra='指定音频和成片的响度包络相关系数依次为 '+ '、'.join(f"{d['sound']['rms_envelope_pearson']:.3f}" for d in (left,right))+'。此数值只描述声音强弱变化。'
    if 'ssim' in left:
        extra='输入帧 SSIM（8 步 / 4 步）为 '+ '，'.join(t+f" {left['ssim'][k]:.3f} / {right['ssim'][k]:.3f}" for k,t in [('first','首帧'),('last','尾帧')] if k in left['ssim'])+'。'
    ratio=left['elapsed']/right['elapsed']
    lines.append(f"| {title} | {life} | {left['elapsed']:.1f} | {right['elapsed']:.1f} | {ratio:.2f}× | {left['engine']:.1f} / {right['engine']:.1f} |")
    cases.append(dict(title=title,intro=hint,detail=f"{life}，种子 {left['seed']}。引擎耗时分别为 {left['engine']:.1f} 秒和 {right['engine']:.1f} 秒。"+extra,clips=clips,frames=124))
with (out/'runs.csv').open('w',newline='') as f:
    w=csv.writer(f); w.writerow(['workflow','scene','steps','seed','state','elapsed_s','engine_s','lufs','preview']);w.writerows(rows)
html=(here.parent/'turbo/viewer.html').read_text()
html=html.replace('原版与 Turbo 有声对比','Turbo 8 步与 4 步').replace('FL2VA','Ref2VA & FL2VA').replace('H3 画面和声音对比','H3 · 8 步与 4 步').replace('右上角的秒数','每个视频上方的秒数').replace('repeat(2,minmax','repeat(2,minmax')
(out/'compare.html').write_text(html.replace('__CASES__',json.dumps(cases,ensure_ascii=False)))
links='\n'.join(f"- [{title} · {steps} 步](../../../../{path})" for _,title,steps,_,_,_,_,_,path in rows)
md="""# H3 四卡实测 · 8 步与 4 步

[有声对比页](compare.html) · [完整计时表](runs.csv)

下载 HTML，在本地浏览器选择场景。支持同步播放、切换音轨、逐帧对齐和下载单条预览。

| 场景 | 运行状态 | 8 步总秒数 | 4 步总秒数 | 耗时比 | 引擎秒数（8 步 / 4 步） |
|---|---|---:|---:|---:|---:|
"""+'\n'.join(lines)+"""

每组固定输入文件、提示词、种子、尺寸和帧率。四张 GPU 为 0–3，顺序 0、2、1、3，TP 2、USP 2。每种条件各测一次。工作流总秒数包含保存，启动场景还包含加载。引擎秒数取自 OmniTiming。不同档位使用各自的权重和采样参数，不能把差异全部归因于步数。原有 50 步使用不同的卡组，未用于这里的倍数比较。

- Ref2VA 8 步用 v1.0 768p，4 步用 v0.1。首帧和首尾帧两档都用 FL2VA v1.2。所有样片均为 1344 × 768、24 fps、124 帧。
- """+cases[2]['detail']+"""
- """+cases[4]['detail']+""" 此指标只在指定画面上计算，动作自然度请查看对比页。
- 测试记录在项目的 `logs/h3/turbo2` 目录。每次推理保留采样步数、适配器加载、原片和预览解码检查、音量与浏览器回放结果。

## 样片

"""+links+'\n'
(out/'README.md').write_text(md)
print(*lines,sep='\n')
