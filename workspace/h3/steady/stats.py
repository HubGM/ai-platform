"""Recompute framing and luma change at 4 Hz from the delivered H3 clips."""
from pathlib import Path
import csv,json,sys,subprocess
import numpy as np
from scipy import ndimage as ndi
root=Path(__file__).resolve().parents[3]
logs=root/'logs/h3/longform'
out=root/'outputs/h3/experiments/steady-20261215'
out.mkdir(mode=0o700,exist_ok=True)
for k in sys.argv[1:]:
    d=json.loads((logs/f'{k}.metrics.json').read_text())
    previous=json.loads((logs/f'{k}.framing.json').read_text())
    folder=Path(d['folder'])
    cmd=[root/'bin/ffmpeg','-nostdin','-v','error','-xerror','-i',folder/'h3.mp4','-vf','fps=4,scale=280:160,format=rgb24','-f','rawvideo','-']
    frames=np.frombuffer(subprocess.check_output(cmd),dtype=np.uint8).reshape(-1,160,280,3)
    rows=[]
    last=None
    for j,frame in enumerate(frames):
        r,g,b=np.moveaxis(frame.astype(np.int16),-1,0)
        labels,total=ndi.label((r>130)&(r-b>65)&(g-b>30)&(g>.55*r)&(r>=g),np.ones((3,3)))
        counts=np.bincount(labels.ravel())
        x=y=None
        area=0
        keep=False
        if total:
            main=counts[1:].argmax()+1
            sy,sx=ndi.find_objects(labels)[main-1]
            area=counts[main]/labels.size
            keep=area>=.0045 and min(sx.start,sy.start,280-sx.stop,160-sy.stop)>=2
            if keep:
                x=round((sx.start+sx.stop)/560,4)
                y=round((sy.start+sy.stop)/320,4)
        luma=(r*.299+g*.587+b*.114)
        diff=None if last is None else round(float(np.mean(abs(luma-last))),3)
        rows.append(dict(t=j/4+.125,keep=int(keep),area_pct=round(float(area)*100,3),x=x,y=y,luma_delta=diff))
        last=luma
    assert len(rows)==d['seconds']*4
    valid=[s for s in rows if s['keep']]
    assert len(rows)-len(valid)==previous['flagged']
    centering=sum(.25<=s['x']<=.75 and .25<=s['y']<=.75 for s in valid)
    with (out/f'{k}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys()); w.writeheader(); w.writerows(rows)
    m=dict(key=k,count=len(rows),keep=len(valid),center=centering,keep_pct=previous['keep_pct'],center_pct=round(100*centering/len(rows),1),
        luma_delta=round(float(np.median([p['luma_delta'] for p in rows[1:]])),2),engine=d['engine'],elapsed=d['elapsed'],
        flags=[p['keep'] for p in rows])
    (out/f'{k}.json').write_text(json.dumps(m))
    m.pop('flags')
    print(m,flush=True)
