"""Check a completed 09 run against the saved ComfyUI prompt and media."""
from pathlib import Path
import json, re, sys, hashlib, sqlite3, subprocess
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'tmp/comfy'))
from check import call,logs
def read(p):return json.loads(p.read_text())
def ff(*args):
    return subprocess.check_output([root/'bin/ffmpeg','-hide_banner','-nostdin','-nostats',*args],stderr=subprocess.STDOUT,text=True)
def main():
    subprocess.run([sys.executable,'-B',root/'tmp/comfy/verify_job.py','09'],check=True,stdout=subprocess.DEVNULL,cwd=root)
    path=logs/'accept-h3/09.acceptance.json'
    v=read(path)
    folder=Path(v['folder'])
    assert call('/api/jobs/'+v['prompt_id'])['status']=='completed'
    with sqlite3.connect('file:'+str(root/'workspace/comfy/private/h3-history.sqlite3')+'?mode=ro',uri=True) as db:
        assert db.execute('SELECT count(*) FROM clips WHERE id=?',(v['prompt_id'],)).fetchone()==(1,)
    meta=read(folder/'timeline.json')
    board=root/'outputs/h3/comfyui'/meta['board']
    assert len(meta['shots'])==3 and meta['state']=='completed'
    assert all(int(c['video']['nb_frames'])==360 and float(c['video']['duration'])==15 for c in v['clips'].values())
    v['shots']=[]
    for i,shot in enumerate(meta['shots']):
        frame=board/f'frame-{i+1:02}.png'
        assert hashlib.sha256(frame.read_bytes()).hexdigest()==shot['spec']['frame']
        assert hashlib.sha256((folder/shot['file']).read_bytes()).hexdigest()==shot['sha256']
        assert shot['start_frame']==120*i and shot['frames']==120
        sim=ff('-ss',str(i*5),'-i',folder/'h3.mp4','-i',frame,'-lavfi','[0:v]trim=end_frame=1,format=yuv444p[x];[1:v]format=yuv444p[y];[x][y]ssim=shortest=1','-f','null','-')
        ssim=float(re.search(r'All:([0-9.]+)',sim)[1])
        vol=ff('-ss',str(i*5),'-t','5','-i',folder/'h3.mp4','-vn','-af','ebur128','-f','null','-')
        level=float(re.findall(r'I:\s+([-0-9.]+) LUFS',vol)[-1])
        assert level>-60
        v['shots'].append(dict(shot=i+1,input_ssim=ssim,lufs=level,reused=shot['reused'],seconds=shot['seconds']))
    ff('-v','error','-y','-i',folder/'h3.mp4','-vf','fps=1,scale=280:160,tile=5x3:padding=3:color=white','-frames:v','1',folder/'preview.jpg')
    for dst in (folder/'validation.json',path):dst.write_text(json.dumps(v,ensure_ascii=False,indent=2))
    print(folder,v['elapsed_seconds'],v['shots'])
if __name__=='__main__':main()
