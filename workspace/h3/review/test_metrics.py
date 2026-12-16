from review import resolve
from metrics import *
from tempfile import TemporaryDirectory
import io
rng=np.random.default_rng(42)
y=rng.integers(25,201,(48,96,168),dtype=np.uint8)
audio=rng.uniform(-.1,.1,(96000,2))
clean=shot_stats(y,audio,24,0)
assert not clean['flags'],clean
assert shot_stats(y,None,24,0)['flags']==['无音频样本']
assert shot_stats(y,np.ones_like(audio),24,0)['rail_fraction']==1
mask=audio.copy()
mask[:48000]=0
assert shot_stats(y,mask,24,2)['flags']==['持续低电平 2.00–3.00 秒']
stuck=y.copy();stuck[12:36]=y[12]
assert shot_stats(stuck,audio,24,0)['still_s']==1
flat=y.copy();flat[0:9]=255
assert shot_stats(flat,audio,24,0)['flat_s']==.375
a=rng.integers(0,255,(64,112),dtype=np.uint8)
assert abs(grid_similarity(a,a)-1)<.00001 and grid_similarity(a,255-a)<.1
for x in ['..','../X','/tmp','minute-1234567890ab/../','--help']:
    try:resolve('board',x)
    except ValueError:pass
    else:raise AssertionError(x)
with TemporaryDirectory(dir=ROOT/'tmp/comfy') as tmp:
    tmp=Path(tmp)
    for silent in (True,False):
        file=tmp/('quiet.mp4' if silent else 'absent.mp4')
        snd=['-f','lavfi','-i','anullsrc=r=48000:cl=stereo','-c:a','aac'] if silent else []
        ff('-f','lavfi','-i','color=c=black:s=168x96:r=24:d=2',*snd,'-t','2','-c:v','libx264','-threads','1',file)
        m=video_stats(file)
        r=m['rows'][0]
        assert r['still_s']==r['flat_s']==2
        if silent:assert not m['issues'] and r['silent_s']==2
        else:assert m['issues']==['缺少音轨'] and r['silent_s'] is None
    print('PASS motion / duplicate / black / white / freeze / silence vs missing track / rail / range / path')
