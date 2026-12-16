from pathlib import Path
import json,hashlib,sys,subprocess
root=Path(__file__).resolve().parents[3]
here=Path(__file__).resolve().parent
logs=root/'logs/h3/longform'
jobs=root/'logs/comfy/accept-h3'
out=root/'outputs/h3/experiments/minute-20261215'
video_root=root/'outputs/h3/comfyui'
def read(p):
    return json.loads(p.read_text())
def write(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2))
def ff(*a):
    return subprocess.check_output([root/'bin/ffmpeg','-v','error','-nostdin','-xerror',*a])
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def board(k):
    history=read(jobs/(k+'.history.json'))
    assert history['status']['status_str']=='success'
    gallery=history['outputs']['2']['images']
    assert len(gallery)==12
    path=video_root/gallery[0]['subfolder']
    m=read(path/'board.json')
    assert len(m['scenes'])==4
    assert sha(path/'reference.png')==m['sha256']==sha(root/'workspace/comfy/input'/m['reference'])
    expected=[h for s in m['scenes'] for h in s['images']]
    assert len(set(expected))==12
    assert all(s['reused']==(k!='28') for s in m['scenes'])
    for n,entry in enumerate(gallery):
        assert entry['subfolder']==m['folder'] and entry['filename']==f'frame-{n+1:02}.png'
        assert sha(path/entry['filename'])==expected[n]
    return path,m
def check_api(k):
    actual=read(root/f'logs/comfy/{k[:2]}-browser.json')
    api=read(root/f'workspace/comfy/{k}-api.json')['prompt']
    assert api.keys()==actual.keys()
    for idx in api:
        assert api[idx]['class_type']==actual[idx]['class_type']
        assert api[idx]['inputs']==actual[idx]['inputs']
