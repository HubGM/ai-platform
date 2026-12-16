from audio_fix import lift,process,ROOT,Path,np
from tempfile import TemporaryDirectory
audio=np.zeros((48000*5,2),np.float32)
audio[:48000]=.1
audio[48000:144000]=.0004
audio[144000:192000]=.2
fixed,events=lift(audio,12)
assert events==[dict(start=1.,end=3.,gain_db=12.)] and np.allclose(fixed[96000],.0004*10**.6)
assert np.array_equal(fixed[144000:],audio[144000:]) and np.array_equal(fixed[:48000],audio[:48000])
assert lift(np.zeros_like(audio),12)[1]==[]
print('PASS quiet intervals, silence, surrounding samples')
with TemporaryDirectory(dir=ROOT/'tmp/storyboard') as tmp:
    process('20261215T105017Z-34c39e67',12,Path(tmp))
