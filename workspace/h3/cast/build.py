from pathlib import Path
import base64,json,subprocess,ast
root=Path(__file__).resolve().parents[3]
here=Path(__file__).resolve().parent
out=root/'outputs/h3/experiments/cast-20261215'
logs=root/'logs/h3/longform'
def read(p):
    return json.loads(p.read_text())
def enc(p):
    return base64.b64encode(p.read_bytes()).decode()
def checks(key):
    if key=='26':key='26cut'
    m=read(out/f'{key}.json')
    assert m['workflow']==key
    results=[ast.literal_eval(s.split(' ',1)[1]) for s in (logs/f'{key}.playback').read_text().splitlines() if s.startswith('h3')]
    assert len(results)==2 and all(r['status']=='ended' and r['audioPeak']>.001 and abs(r['duration']-15)<.08 for r in results)
    return m
if __name__=='__main__':
    clips=[]
    tmp=root/'tmp/longform/cast'
    tmp.mkdir(exist_ok=True)
    for key in ['26','27']:
        m=checks(key)
        src=Path(m['folder'])/'h3-vscode.mp4'
        dst=tmp/(m['workflow']+'.mp4')
        if not dst.exists() or dst.stat().st_mtime<src.stat().st_mtime:
            part=tmp/f'{key}.part.mp4'
            subprocess.run([root/'bin/ffmpeg','-y','-nostdin','-v','error','-xerror','-i',src,
                '-vf','scale=840:480:flags=lanczos','-c:v','libx264','-threads','4','-preset','veryfast','-crf','18',
                '-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',part],check=True)
            part.replace(dst)
        clips.append(dict(blob=enc(dst),d=[round(j['raw_delta'],2) for j in m['joins']]))
    api=read(Path(m['folder'])/'api.json')['prompt']
    stills=[enc(root/'workspace/comfy/input'/api[idx]['inputs']['image']) for idx in ('5','6','7')]
    data=json.dumps(dict(clips=clips,stills=stills))
    (out/'review.html').write_text((here/'review.html').read_text().replace('__DATA__',data))
