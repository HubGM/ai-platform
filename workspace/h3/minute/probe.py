"""Inspect the cache for the four example scenes, independent of the video server."""
from common import *
from datetime import datetime
import re
def run():
    clips={}
    for manifest in (root/'cache/storyboard/camera-5s').glob('*.json'):
        data=read(manifest)
        k=data['spec']['seed']-215260
        if 0<=k<12 and data['spec']['prompt'].startswith('同一位成年女守塔人'):
            clips[k]=manifest.parent/data['file']
    print(datetime.now().strftime('%H:%M:%S'),len(clips),'of 12')
    for i in range(4):
        dest=out/f'raw-{i+1}.jpg'
        if dest.exists() or any(i*3+j not in clips for j in range(3)):continue
        args=[]
        for j in range(3):args.extend(['-i',clips[i*3+j]])
        inputs=';'.join(f'[{j}:v]fps=1,scale=252:144,tile=5x1:padding=2[v{j}]' for j in range(3))
        ff('-y',*args,'-filter_complex',inputs+';[v0][v1][v2]vstack=inputs=3[grid]','-map','[grid]','-frames:v','1',dest)
if __name__=='__main__':run()
