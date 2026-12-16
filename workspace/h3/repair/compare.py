"""Read-only comparison of sibling takes using 36 reviews and 35 measurements."""
import argparse,base64,csv,json,os,re,sys,tempfile,uuid
from html import escape
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'vision'))
from worker import MEDIA,ROOT,locate,read,sha,ff
from metrics import film_stats

FIELDS=['外观','动作','机位']
GRADE={'通过':0,'待核':1,'异常':2}

def choose(rows):
    first=rows[0]
    candidates=[first]
    for row in rows[1:]:
        if row['warnings'] or any(GRADE[row[k]]>GRADE[first[k]] for k in FIELDS):
            continue
        if any(row[k]=='异常' for k in FIELDS):
            continue
        if any(first[k]=='异常' and row[k]!='通过' for k in FIELDS):
            continue
        if first['warnings'] or any(GRADE[row[k]]<GRADE[first[k]] for k in FIELDS):
            candidates.append(row)
    if len(candidates)==1:
        return first,'没有候选满足改进条件，保留原版'
    best=min(candidates[1:],key=lambda r:sum(r[k]=='待核' for k in FIELDS))
    return best,'技术检查未报警，原有异常通过复审，其他分项未降级'

def list_films():
    found=[]
    for f in MEDIA.glob('*/shots.json'):
        if re.fullmatch(r'\d{8}T\d{6}Z-[a-f0-9]{8}',f.parent.name) and f.resolve()==f:
            meta=read(f)
            if 'retake' in meta and (f.parent/'h3.mp4').is_file():
                found.append((f,meta))
    return sorted(found,key=lambda pair:pair[0].stat().st_mtime_ns,reverse=True)

def review_index():
    index={}
    for p in sorted((MEDIA/'vision').glob('vision-*/review.json'),key=lambda p:p.stat().st_mtime_ns,reverse=True):
        if p.resolve()!=p:
            continue
        data=read(p)
        if data.get('report')==p.parent.name:
            index.setdefault((data['source'],data['manifest'],data['sha256']),data)
    return index

def collect(name):
    films=list_films()
    if not films:
        raise ValueError('没有重拍记录')
    if name in ('latest','最新'):
        name=films[0][0].parent.name
    _,meta,_=locate(name)
    if not meta.get('retake'):
        raise ValueError('请输入 37 或 38 生成的重拍版本编号')
    shot=meta['retake']['shot']
    parent=meta['retake']['source']
    movie,original,_=locate(parent)
    ref=original['shots'][shot-1]
    goal=ref.get('goal',ref['spec']['prompt'])
    reviews=review_index()
    related=[(movie.parent,original)]
    for path,data in films:
        tag=data['retake']
        if tag['shot']==shot and tag['source']==parent:
            related.append((path.parent,data))
    rows=[]
    skipped=[]
    for folder,data in related:
        shots=data['shots']
        review=reviews.get((folder.name,sha(folder/'shots.json'),sha(folder/'h3.mp4')))
        if (not review or len(shots)!=len(original['shots']) or review['rows'][shot-1]['goal']!=goal or
            any(a['sha256']!=b['sha256'] for a,b in zip(shots,original['shots']) if a['index']!=shot)):
            if folder.name in (name,parent):
                raise ValueError('缺少可比的审片记录，请核对镜头并运行 36 检查 '+folder.name)
            skipped.append(folder.name)
            continue
        result=review['rows'][shot-1]['result']
        stats=film_stats(folder)
        metrics=stats['rows'][shot-1]
        warnings=stats['issues']+metrics['flags']
        label='原版' if folder.name==parent else ('更换首帧' if 'replacement' in data['retake'] else '沿用首帧')
        rows.append(dict(film=folder.name,review=review['report'],kind=label,shot=shot,
                    warnings=warnings,rms_dbfs=metrics['rms_dbfs'],evidence=result['机位']['evidence'],
                    **{k:result[k]['status'] for k in FIELDS}))
    return rows,skipped

def publish(rows,skipped,out):
    best,why=choose(rows)
    shot=best['shot']
    lines=[f'第 {shot} 镜 · {len(rows)} 个版本','建议保留 '+best['film'],why]
    cards=[]
    for i,r in enumerate(rows):
        name=r['film']
        flags='、'.join(r['warnings']) or '本镜未触发技术提示'
        status='　'.join(k+r[k] for k in FIELDS)
        lines.extend(['',r['kind']+'　'+name,status,flags])
        clip=out/f'take-{i+1:02}.mp4'
        still=out/f'take-{i+1:02}.jpg'
        ff('-ss',str((shot-1)*5),'-i',MEDIA/name/'h3.mp4','-t','5','-vf','scale=840:-2',
           '-c:v','libx264','-preset','veryfast','-crf','19','-threads','3','-pix_fmt','yuv420p',
           '-c:a','libmp3lame','-b:a','160k','-movflags','+faststart',clip)
        ff('-ss','2.5','-i',clip,'-frames:v','1','-q:v','3',still)
        encoded=base64.b64encode(clip.read_bytes()).decode()
        badge=' · 建议保留' if best is r else ''
        cards.append(f"""<article><h2>{r['kind']}{badge}</h2><small>{name}</small>
<video controls muted playsinline preload="auto" src="data:video/mp4;base64,{encoded}"></video>
<button>试听此版</button><p>{escape(status)}</p><p>{escape(r['evidence'])}</p><small>{escape(flags)}</small></article>""")
    if skipped:
        lines.append('未纳入对比的版本 '+', '.join(skipped))
    (out/'summary.txt').write_text('\n'.join(lines))
    (out/'selection.json').write_text(json.dumps(dict(recommended=best['film'],reason=why,rows=rows,skipped=skipped),ensure_ascii=False,indent=2))
    with (out/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['film','kind','shot','review',*FIELDS,'rms_dbfs','warnings'],extrasaction='ignore')
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(r,warnings=' / '.join(r['warnings'])))
    page=(HERE/'compare.html').read_text().replace('@@SHOT@@',str(shot)).replace('@@WHY@@',why).replace('@@CARDS@@',''.join(cards))
    (out/'index.html').write_text(page)

def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('film')
    rows,skipped=collect(parser.parse_args().film)
    base=MEDIA/'comparisons'
    if base.resolve()!=base or ROOT.stat().st_dev==Path('/').stat().st_dev or MEDIA.stat().st_dev!=ROOT.stat().st_dev:
        raise ValueError('请检查数据盘')
    base.mkdir(mode=0o700,exist_ok=True)
    if base.stat().st_dev!=ROOT.stat().st_dev:
        raise ValueError('对照结果应保存在项目盘')
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        folder=base/('compare-'+uuid.uuid4().hex[:12])
        publish(rows,skipped,Path(tmp))
        Path(tmp).rename(folder)
    print(folder.name)

if __name__=='__main__':
    main()
