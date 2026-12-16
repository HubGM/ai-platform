from boards import *
import numpy as np
import re,csv

def frames(f):
    buf=ff('-i',f,'-vf','scale=168:96,format=gray','-f','rawvideo','-')
    return np.frombuffer(buf,np.uint8).reshape(-1,96,168).astype(np.int16)
def validate():
    folder,plan,b,bt=board('32c')
    _,replay,meta,t=board('33')
    assert not plan['reused'] and replay['reused'] and replay['result']==plan['result']
    assert all(s['reused'] for s in meta['scenes'])
    assert [s['images'] for s in b['scenes']]==[s['images'] for s in meta['scenes']]
    job=read(jobs/'33.acceptance.json')
    dest=Path(job['folder'])
    for x in job['clips'].values():
        assert x['decoded'] and x['download_checked'] and int(x['video']['nb_frames'])==720
        assert abs(float(x['audio']['duration'])-30)<.09
    film=dest/'h3.mp4'
    shots=read(dest/'shots.json')['shots']
    assert len(shots)==6 and len({s['sha256'] for s in shots})==6
    times=[float(t) for t in re.findall(r'OmniTiming.*engine=([0-9.]+)s',(log/'33.events').read_text())]
    assert len(times)==6
    samples=list(csv.reader((log/'33-samples.csv').read_text().splitlines()))[1:]
    assert {int(r[1]) for r in samples}=={5,6,8,9}
    signal=np.frombuffer(ff('-i',film,'-vn','-ar','16000','-ac','1','-f','f32le','-'),'<f4').astype(float)
    assert abs(len(signal)/16000-30)<.08
    level=10*np.log10(np.mean(signal[:480000].reshape(6,80000)**2,axis=1)+1e-12)
    assert min(level)>-75
    video=frames(film)
    assert len(video)==720
    results=[]
    actions=[v.strip() for line in plan['script'].splitlines() for v in line.split('|')]
    for i,s in enumerate(shots):
        spec=s['spec']
        assert not s['reused'] and s['start_frame']==120*i and s['scene']==i//3+1
        assert spec['seed']==24150+i and spec['steps']==4 and spec['audio']=='native'
        assert spec['prompt']==plan['subject']+'\n'+actions[i] and spec['last'] is None
        clip=root/s['file']
        assert sha(clip)==s['sha256']
        y=frames(clip)
        assert len(y)==124
        deviation=np.mean(np.abs(y[:120]-video[120*i:120*(i+1)]))
        assert deviation<4
        results.append(dict(index=i+1,start=i*5,action=actions[i],engine_s=times[i],rms_dbfs=round(float(level[i]),2),mean_delta=round(float(deviation),3)))
    data=dict(board=str(folder),dest=str(dest),board_s=bt,planner_s=plan['result']['seconds'],video_s=t,
        peak_GiB=round(max(float(r[2]) for r in samples)/1024,2),peak_C=max(float(r[5]) for r in samples),
        engine_s=round(sum(times),2),shots=results)
    ff('-y','-i',film,'-vf','fps=1,scale=280:160,tile=5x6:padding=2','-q:v','2','-frames:v','1',out/'frames.jpg')
    write(out/'metrics.json',data)
    print(data)
if __name__=='__main__':validate()
