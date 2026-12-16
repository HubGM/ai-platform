"""Inspect one local asset without enqueueing inference or changing source files."""
from pathlib import Path
import argparse, base64, csv, json, os, re, subprocess, sys, tempfile
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from metrics import ROOT, MEDIA, LIMITS, REV, board_stats, film_stats, ff

def resolve(kind,job):
    if kind=='board':
        parent,pattern,required=MEDIA/'storyboards',r'minute-[a-f0-9]{12}','board.json'
    elif kind=='film':
        parent,pattern,required=MEDIA,r'(?:\d{8}T\d{6}Z-[a-f0-9]{8}|recut-[a-z0-9_]{8})','h3.mp4'
    else:raise ValueError('未知类型')
    if job in ('latest','最新'):
        items=[p for p in parent.glob('*/'+required) if re.fullmatch(pattern,p.parent.name) and p.resolve()==p]
        if not items:raise ValueError('暂无可检查的记录')
        job=max(items,key=lambda p:p.stat().st_mtime_ns).parent.name
    if not re.fullmatch(pattern,job):raise ValueError('请填写编号或 latest，不接受路径')
    folder=parent/job
    src=folder/required
    if not src.is_file() or src.resolve()!=src or src.stat().st_dev!=ROOT.stat().st_dev:
        raise ValueError('找不到本地分镜或原片，请检查编号')
    return folder

def url(blob,mime='image/jpeg'):
    return 'data:'+mime+';base64,'+base64.b64encode(blob).decode()

def summary(kind,job,result):
    warnings=sum(bool(r['flags']) for r in result['rows'])
    lines=[job]
    if kind=='board':
        lines.append(f"{len(result['rows'])} 组三镜 · {warnings} 组建议复核")
        for r in result['rows']:
            rank=f"同提示词第 {r['rank']}/{r['alternatives']} " if r['rank'] else ''
            lines.append(f"第 {r['index']} 组  {rank}种子 {r['seed']}  最高相似度 {r['closest']:.3f}")
            lines.extend(r['flags'])
        lines.append('排序只看画面技术指标和构图差异，请自行核对人物、手脚和剧情。')
    else:
        lines.append(f"{result['duration']:.2f} 秒 · {result['frames']} 帧 · {warnings} 段建议复核")
        lines.extend(result['issues'])
        for r in result['rows']:
            audio=f"{r['rms_dbfs']:.1f} dBFS" if r['rms_dbfs'] is not None else '无音频'
            lines.append(f"{r['start']:g}–{r['end']:g} 秒  {audio}  最长低变化 {r['still_s']:.2f} 秒")
            lines.extend(r['flags'])
        lines.append('低电平和静止可能是创作意图，请回放确认。')
    return '\n'.join(lines)

def assets(kind,folder,output,rows):
    items=[]
    if kind=='board':
        for row in rows:
            images=[]
            for j in range(3):
                index=3*(row['index']-1)+j+1
                with Image.open(folder/f'frame-{index:02}.png') as im:
                    file=output/f'still-{index:02}.jpg'
                    im.convert('RGB').resize((672,384),Image.Resampling.LANCZOS).save(file,quality=90)
                    images.append(url(file.read_bytes()))
            cmd=[ROOT/'bin/h3-story','--export',folder.name,'--scene',str(row['index']),'--stdout']
            child=subprocess.run(cmd,capture_output=True,timeout=30)
            graph=json.loads(child.stdout) if not child.returncode else None
            items.append(dict(images=images,graph=graph))
        return dict(assets=items)
    src=folder/'h3.mp4'
    proxy=output/'preview.mp4'
    ff('-i',src,'-map','0:v:0','-map','0:a:0?','-vf','scale=840:-2','-t','65',
       '-c:v','libx264','-threads','3','-crf','21','-preset','veryfast','-pix_fmt','yuv420p',
       '-c:a','libmp3lame','-b:a','128k','-movflags','+faststart',proxy)
    preview=url(proxy.read_bytes(),'video/mp4')
    proxy.unlink()
    for r in rows:
        jpg=ff('-ss',str((r['start']+r['end'])/2),'-i',src,'-frames:v','1','-vf','scale=336:-2',
               '-q:v','2','-c:v','mjpeg','-f','image2pipe','-')
        (output/f"still-{r['index']:02}.jpg").write_bytes(jpg)
        items.append(dict(image=url(jpg)))
    return dict(assets=items,preview=preview)

def save_report(kind,folder):
    base=MEDIA/'reviews'
    if base.resolve()!=base or ROOT.stat().st_dev==Path('/').stat().st_dev:
        raise ValueError('请检查项目数据盘')
    base.mkdir(exist_ok=True,mode=0o700)
    if base.stat().st_dev!=ROOT.stat().st_dev:raise ValueError('输出必须位于项目盘')
    result=(board_stats if kind=='board' else film_stats)(folder)
    result.update(kind=kind,source=folder.name,revision=REV,limits=LIMITS)
    with tempfile.TemporaryDirectory(prefix='build-',dir=base) as tmp:
        output=Path(tmp)
        display=dict(**result,**assets(kind,folder,output,result['rows']))
        html=Path(__file__).with_name('page.html').read_text().replace('__DATA__',json.dumps(display,ensure_ascii=False).replace('<',r'\u003c'))
        (output/'review.html').write_text(html)
        (output/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        (output/'summary.txt').write_text(summary(kind,folder.name,result))
        with (output/'details.csv').open('w',newline='',encoding='utf-8-sig') as f:
            keys=[k for k in result['rows'][0] if k not in ('images','pairs','group')]
            w=csv.DictWriter(f,['source']+keys)
            w.writeheader()
            for row in result['rows']:
                values={k:row[k] for k in keys}
                values.update(source=folder.name,flags=' / '.join(row['flags']))
                w.writerow(values)
        dest=base/output.name.replace('build-','review-',1)
        if dest.exists():raise FileExistsError(dest)
        output.rename(dest)
    return dest

if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description='离线筛查 H3 分镜与成片。输出可下载的 review.html、CSV 和 JSON。')
    parser.add_argument('kind',choices=('board','film'))
    parser.add_argument('job',nargs='?',default='latest',help='分镜或成片目录编号，默认 latest')
    parser.add_argument('--path-only',action='store_true')
    args=parser.parse_args()
    try:
        dest=save_report(args.kind,resolve(args.kind,args.job.strip()))
    except (ValueError,OSError,KeyError,subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    if not args.path_only:print((dest/'summary.txt').read_text())
    print(dest/'review.html')
