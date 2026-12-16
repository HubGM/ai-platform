"""Full frame pass on the paper boat compositions to catch brief excursions between samples."""
from pathlib import Path
import csv, json, sys, subprocess
import numpy as np
from scipy import ndimage as ndi
root=Path(__file__).resolve().parents[3]
out=root/'outputs/h3/experiments/steady-20261215'
for key in sys.argv[1:]:
    assert key in ('23','24')
    metrics=json.loads((root/f'logs/h3/longform/{key}.metrics.json').read_text())
    file=Path(metrics['folder'])/'h3.mp4'
    video=subprocess.check_output([root/'bin/ffmpeg','-nostdin','-v','error','-xerror','-i',file,
        '-vf','scale=280:160,format=rgb24','-f','rawvideo','-'])
    frames=np.frombuffer(video,dtype=np.uint8).reshape(-1,160,280,3)
    assert len(frames)==metrics['seconds']*24
    rows=[]
    for j,img in enumerate(frames):
        r,g,b=np.moveaxis(img.astype(np.int16),-1,0)
        labels,n=ndi.label((r>130)&(r-b>65)&(g-b>30)&(g>.55*r)&(r>=g),np.ones((3,3)))
        if not n:
            rows.append((j,j/24,0,None,None,0))
            continue
        areas=np.bincount(labels.ravel())
        main=areas[1:].argmax()+1
        sy,sx=ndi.find_objects(labels)[main-1]
        x=(sx.start+sx.stop)/560
        y=(sy.start+sy.stop)/320
        area=areas[main]/labels.size
        eligible=area>=.0045 and min(sx.start,sy.start,280-sx.stop,160-sy.stop)>=2
        rows.append((j,round(j/24,5),round(100*area,3),round(100*x,2),round(100*y,2),int(eligible and .25<=x<=.75 and .25<=y<=.75)))
    with (out/f'{key}-track.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['frame','seconds','area_pct','x_pct','y_pct','centered'])
        w.writerows(rows)
    print(key,len(rows),sum(r[-1] for r in rows),[(min(x),max(x)) for x in zip(*(r[2:5] for r in rows if r[-1]))])
