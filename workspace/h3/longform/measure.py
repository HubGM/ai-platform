"""Scene-specific proxy to flag possible framing loss, not an object detector."""
import sys,hashlib,ast,json,csv,subprocess
import numpy as np
from scipy import ndimage as ndi
from pathlib import Path
root=Path(__file__).resolve().parents[3]
log=root/'logs/h3/longform'
def ff(*args):return subprocess.check_output([root/'bin/ffmpeg','-v','error','-nostdin','-xerror',*args])
def read(p):return json.loads(p.read_text())
def locate(frame):
    r,g,b=np.moveaxis(frame.astype(np.int16),-1,0)
    warm=(r>130)&(r-b>65)&(g-b>30)&(g>.55*r)&(r>=g)
    labels,n=ndi.label(warm,np.ones((3,3)))
    if not n:return 0,True
    count=np.bincount(labels.ravel());k=count[1:].argmax()+1
    row,col=ndi.find_objects(labels)[k-1]
    edge=min(row.start,col.start,frame.shape[0]-row.stop,frame.shape[1]-col.stop)<2
    return count[k]/labels.size,bool(edge)
for i in sys.argv[1:]:
    d=read(root/f'logs/comfy/accept-h3/{i}.acceptance.json')
    path=Path(d['folder'])
    dur=30 if i in ('20','20pair','22','23','25') else 60
    f=path/'h3.mp4'
    data=np.frombuffer(ff('-i',f,'-vf','fps=4,scale=280:160,format=rgb24','-f','rawvideo','-'),dtype=np.uint8).reshape(-1,160,280,3)
    assert len(data)==4*dur
    samples=[]
    for j,frame in enumerate(data):
        ratio,edge=locate(frame)
        samples.append([j/4+.125,round(100*ratio,3),int(edge),int(ratio>=.0045 and not edge)])
    with (path/'framing.csv').open('w',newline='') as out:
        w=csv.writer(out);w.writerow(['seconds','largest_yellow_pct','edge','in_view_proxy']);w.writerows(samples)
    flagged=[j[0] for j in samples if not j[3]]
    result=dict(seconds=dur,workflow=i,folder=str(path),samples=len(data),flagged=len(flagged),elapsed=d['elapsed_seconds'],
        keep_pct=round((len(data)-len(flagged))/len(data)*100,1),locations=flagged)
    print(i,len(data),len(flagged),result['keep_pct'],np.percentile([j[1] for j in samples],[1,10,50,90]),flagged[:6])
    if i in ('22','22b','23','24'):
        result['engine']=sum(float(t) for t in __import__('re').findall(r'OmniTiming.*engine=([0-9.]+)s',(log/f'{i}.events').read_text()))
        assert result['engine']>0
        shots=read(path/'shots.json')['shots']
        assert len(shots)==dur//10
        for n,s in enumerate(shots):
            assert s['reused']==(i in ('22b','24') and n<3)
            assert hashlib.sha256((root/s['file']).read_bytes()).hexdigest()==s['sha256']
        if i in ('22b','24'):
            short=read(root/'logs/comfy/accept-h3'/('22.acceptance.json' if i=='22b' else '23.acceptance.json'))
            prev=read(Path(short['folder'])/'shots.json')['shots']
            assert [j['sha256'] for j in prev]==[j['sha256'] for j in shots[:3]]
        result['reused']=sum(int(s['reused']) for s in shots)
        assert len(set(s['sha256'] for s in shots))==len(shots)
        ff('-y','-i',f,'-vf',f'fps=1/2.5,scale=280:160,tile=4x{dur//10}:padding=2','-frames:v','1',path/'overview.jpg')
        y=np.frombuffer(ff('-i',f,'-vn','-ar','16000','-ac','2','-f','f32le','-'),dtype='<f4').reshape(-1,2).astype(float)
        result['audio_db']=[round(float(10*np.log10(np.mean(y[n*16000:(n+1)*16000]**2)+1e-13)),2) for n in range(dur)]
        result['cut_audio_db']=[round(float(10*np.log10(np.mean(y[n*16000-800:n*16000+800]**2)+1e-13)),2) for n in range(10,dur,10)]
        for c in d['clips'].values():
            assert int(c['video']['nb_frames'])==dur*24 and abs(float(c['audio']['duration'])-dur)<.08
        print('cuts',result['cut_audio_db'],'reused',result['reused'])
    (log/f'{i}.framing.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
