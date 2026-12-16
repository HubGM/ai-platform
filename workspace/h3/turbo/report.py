"""Build a self-contained A/B player from the six validated local jobs."""
from pathlib import Path
import base64,csv,json,re
from ready import root,sha
here=Path(__file__).resolve().parent
out=root/'outputs/h3/experiments/turbo-20261214'
out.mkdir(exist_ok=True)
logs=root/'logs/comfy/accept-h3'
def read(p):return json.loads(p.read_text())
jobs={i:read(logs/(i+'.acceptance.json')) for i in ('02','03','09','12','13','14')}
def timeline(i):return read(Path(jobs[i]['folder'])/'timeline.json')['shots']
def prompt(i):return read(logs/(i+'.history.json'))['prompt'][2]
base,quick=timeline('09'),timeline('14')
assert len(base)==len(quick)==3
for a,b in zip(base,quick):
    assert not a['reused'] and not b['reused']
    x,y=a['spec'],b['spec']
    assert x['frame']==y['frame'] and x['params']==y['params']
    assert x['args']=={k:v for k,v in y['args'].items() if k!='lora'}
    assert y['args']['lora']['scale']==1 and y['adapter_sha256']==sha
    assert y['sampling']['num_inference_steps']==8 and x['sampling']['num_inference_steps']==50
    assert y['sampling']==dict(x['sampling'],num_inference_steps=8)
for a,b in [('02','12'),('03','13')]:
    assert prompt(a)['3']['inputs']['prompt']==prompt(b)['3']['inputs']['prompt']
    assert prompt(a)['1']['inputs']['seed']==prompt(b)['3']['inputs']['seed']==1209
    for k,v in jobs[a]['frames'].items():
        if v['conditioned']:
            assert jobs[b]['frames'][k]['conditioned'] and jobs[b]['frames'][k]['input_sha256']==v['input_sha256']
events=(root/'logs/h3/accel/events.txt').read_text()
assert len(set(re.findall(r'pid=(\d+)\).*MiniMax-H3 Turbo adapter .*8 denoiser forwards',events)))==4
assert re.findall(r'Video sampling params: steps=(\d+).*?seed=(\d+)',events)[:5]==[('8','1209')]*2+[('8',str(s['spec']['sampling']['seed'])) for s in quick]
assert len(re.findall(r'OmniTiming.*engine=',events))>=5
(out/'events.txt').write_text(events)
old,new=[sum(s['seconds'] for s in shots[1:])/2 for shots in (base,quick)]
gain=old/new
summary=f'第 2、3 镜均在 H3 已加载时生成。每镜平均从 {old:.1f} 秒降到 {new:.1f} 秒，约快 {gain:.2f} 倍。'
cases=[]
rows=[]
for i,j,title,intro,detail in [
 ('09','14','纸船 · 三镜头','在第 5 秒和第 10 秒切换镜头。可对比纸船的形状、运动和水声。',summary+'09 含模型冷启动，14 沿用 13 的模型。'),
 ('02','12','庭院 · 首帧','只有第一帧固定。注意水滴落点、涟漪和声音的时机。','12 含 H3 首次加载。两次都以相同输入图、提示词和种子 1209 开始。'),
 ('03','13','庭院 · 首尾帧','起点和终点都给定。逐帧查看两版怎样衔接水滴和水面。','13 沿用 12 已加载的 H3。首尾帧分数只反映与输入画面的贴合程度。')]:
    clips=[]
    for k,steps,name in [(i,50,'H3'),(j,8,'Turbo')]:
        d=jobs[k];raw=d['clips']['h3.mp4'];path=Path(d['folder'])
        preview=path/'h3-vscode.mp4'
        frames=int(raw['video']['nb_frames'])
        assert raw['decoded'] and raw['levels']['LUFS']>-60 and frames==(360 if j=='14' else 124)
        clips.append(dict(label=f'{k}　{name} · {steps} 步',time=d['elapsed_seconds'],src=base64.b64encode(preview.read_bytes()).decode()))
        rows.append([k,title,steps,d['elapsed_seconds'],raw['levels']['LUFS'],frames,preview.relative_to(root)])
    cases.append(dict(title=title,intro=intro,detail=detail,frames=frames,clips=clips))
(out/'compare.html').write_text((here/'viewer.html').read_text().replace('__CASES__',json.dumps(cases,ensure_ascii=False)))
with (out/'runs.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['workflow','scene','steps','workflow_s','raw_lufs','frames','preview']);w.writerows(rows)
table='\n'.join(f'| {k} | {title} | {steps} | {elapsed:.1f} | {lufs} | [播放](../../../../{p}) |' for k,title,steps,elapsed,lufs,_,p in rows)
shots='\n'.join(f"| {n} | {a['seconds']:.2f} | {b['seconds']:.2f} | {b['input_ssim']:.3f} | {b['lufs']} |" for n,(a,b) in enumerate(zip(jobs['09']['shots'],jobs['14']['shots']),1))
(out/'README.md').write_text(f"""# 四卡 H3 · 8 步与 50 步实测

[离线同步对比](compare.html) · [计时表](runs.csv) · [采样日志摘录](events.txt)

下载一个 HTML 文件即可在浏览器内切换三组样片、逐帧比较、单独试听任一侧。两版使用相同的提示词、输入画面和种子，预览均做了响度调整。

{summary} 两组均只跑了一次完整流程，原版和 Turbo 的模型加载状态不同。09 的第一镜包含 H3 启动。12 冷启动，13、14 连续运行。请勿直接用总时长之比推算加速倍数。

| 工作流 | 样片 | 步数 | 总秒数 | 原片 LUFS | 预览 |
| --- | --- | ---: | ---: | ---: | --- |
{table}

## 纸船短片

三张分镜的 SHA-256 一一相同。提示词、种子、音视频参数均匹配。两版均未复用已有视频。每镜取 120 帧，共 360 帧。

| 镜号 | 50 步秒数 | 8 步秒数 | 8 步起始帧 SSIM | 8 步 LUFS |
| --- | ---: | ---: | ---: | ---: |
{shots}

## 庭院短片

12 的首帧 SSIM 为 {jobs['12']['frames']['first']['ssim']:.4f}。13 的首帧和尾帧分别为 {jobs['13']['frames']['first']['ssim']:.4f}、{jobs['13']['frames']['last']['ssim']:.4f}。单镜请求 5 秒，实际 124 帧。SSIM 只衡量指定帧与输入图片的相似度。动作、声音同步和提示词符合程度仍需看片判断。

## 复现条件

GPU 5、8、6、9，TP 2，USP 2，1344 × 768，24 fps，原生音频。vLLM-Omni 0.34.0，FL2VA 与 [LightX2V Turbo v1.2](https://huggingface.co/lightx2v/Minimax-h3-Turbo/tree/ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e) BF16，LoRA 系数 1。适配器 SHA-256 为 `{sha}`。实际重测请关闭镜头复用并确认采样日志有新请求。修改种子会改变画面。
""")
print(summary,shots,sep='\n')
