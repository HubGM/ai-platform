from audio_fix import np,ROOT,ff,video_hash,json,lift
media=ROOT/'outputs/h3/comfyui'
src=media/'20261215T105017Z-34c39e67/h3.mp4'
target=media/json.loads((ROOT/'logs/comfy/accept-h3/39.history.json').read_text())['outputs']['4']['images'][0]['subfolder']/'h3.mp4'
assert video_hash(src)==video_hash(target)
print('Same video',video_hash(src),target)
def audio(p):
    return np.frombuffer(ff('-i',p,'-map','0:a:0','-t','60','-f','f32le','-'),'<f4').reshape(-1,2)
a,b=audio(src),audio(target)
assert a.shape==b.shape==(2880000,2)
def level(x):
    return 10*np.log10(np.mean(x.astype(float)**2)+1e-12)
for e in lift(a,12)[1]:
    s=slice(int(e['start']*48000),int(e['end']*48000))
    old,new=level(a[s]),level(b[s])
    print(e['start'],e['end'],round(float(old),2),round(float(new),2),round(float(new-old),2))
    assert 7<new-old<13
print('peak',float(np.max(np.abs(b))))
assert np.max(np.abs(b))<1
