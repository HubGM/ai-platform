from pathlib import Path
import sys, re
sys.path.insert(0,'workspace/h3/dual')
from preload import *
for group in GROUPS:
    size=0
    count=0
    for path in paths(ROOT/'models/MiniMax-H3/FL2VA',group):
        with path.open('rb') as f:pg=residency(f,path.stat().st_size)
        missing=pg.count(0)*4096
        if missing:
            print(path.name,round(missing/1024**2),pg.count(b'\x01\x00'))
            size+=missing
            count+=pg.count(b'\x01\x00')
    print(group,round(size/1024**2),'MiB left',count,'gaps')
