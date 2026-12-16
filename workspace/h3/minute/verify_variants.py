from common import *
import re
p=read(jobs/'29preview.acceptance.json')
movie=read(jobs/'29.acceptance.json')
for c in p['clips'].values():
    assert int(c['video']['nb_frames'])==360
o=read(Path(movie['folder'])/'shots.json')['shots']
s=read(Path(p['folder'])/'shots.json')['shots']
assert len(s)==3 and all(x['reused'] for x in s)
assert [x['sha256'] for x in s]==[x['sha256'] for x in o[:3]]
assert all(x['reused'] for x in read(Path(p['folder'])/'shots.json')['board']['scenes'])
path,base=board('28')
alt=read(jobs/'28alt.history.json')
assert alt['status']['status_str']=='success'
folder=video_root/alt['outputs']['2']['images'][0]['subfolder']
other=read(folder/'board.json')
assert other['sha256']==base['sha256']
assert [x['reused'] for x in other['scenes']]==[True,True,True,False]
assert all(x['images']==y['images'] for x,y in zip(base['scenes'][:3],other['scenes'][:3]))
assert set(base['scenes'][-1]['images']).isdisjoint(other['scenes'][-1]['images'])
assert len(read(folder/'generated/result.json')['frames'])==3
for i,h in enumerate(x for row in other['scenes'] for x in row['images']):
    assert sha(folder/f'frame-{i+1:02}.png')==h
ff('-y','-start_number','10','-i',folder/'frame-%02d.png','-vf','scale=420:240,tile=3x1:padding=3','-frames:v','1',out/'alternate.jpg')
messages=alt['status']['messages']
d=dict(preview=p['folder'],preview_elapsed=p['elapsed_seconds'],alt=str(folder),
       alt_elapsed=(messages[-1][-1]['timestamp']-messages[0][-1]['timestamp'])/1000)
write(out/'reuse.json',d)
print(d)
