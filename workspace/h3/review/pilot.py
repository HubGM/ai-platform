from pathlib import Path
import numpy as np
from PIL import Image
import json
def sim(a,b):
    u,v=[x.reshape(8,8,14,8).transpose(0,2,1,3).reshape(-1,64) for x in [a,b]]
    x,y=u.mean(1),v.mean(1)
    cov=(u*v).mean(1)-x*y
    return ((2*x*y+6.5)/(x*x+y*y+6.5)*(2*cov+58.5)/(u.var(1)+v.var(1)+58.5)).mean()
if __name__=='__main__':
 for f in sorted(Path('outputs/h3/comfyui/storyboards').glob('minute-*/board.json')):
    m=json.loads(f.read_text())
    for i,s in enumerate(m['scenes']):
        if s['reused']:continue
        arr=[np.asarray(Image.open(f.parent/f'frame-{i*3+j+1:02}.png').convert('L').resize((112,64)),float) for j in range(3)]
        print(f.parent.name,i+1,s['seeds'][0], 'ssim', [round(float(sim(a,b)),3) for a,b in [(arr[0],arr[1]),(arr[1],arr[2]),(arr[0],arr[2])]],'edge',[round(float(np.abs(np.diff(a,axis=1)).mean()),1) for a in arr])
