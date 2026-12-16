from pathlib import Path
import json,subprocess,sys,hashlib
root=Path.cwd()
out=root/'outputs/h3/experiments/director-20261215'
jobs=root/'logs/comfy/accept-h3'
media=root/'outputs/h3/comfyui'
log=root/'logs/h3/longform'
def read(f):
    return json.loads(f.read_text())
def write(f,d):
    f.write_text(json.dumps(d,ensure_ascii=False,indent=2))
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def ff(*args):
    return subprocess.check_output([root/'bin/ffmpeg','-nostdin','-v','error','-xerror','-threads','3',*args])
def board(k):
    history=read(jobs/f'{k}.history.json')
    assert history['status']['status_str']=='success'
    folder=media/history['outputs']['2']['images'][0]['subfolder']
    meta=read(folder/'board.json')
    plan=read(folder/'direction.json')
    assert len(plan['result']['shots'])==6 and len(meta['scenes'])==2
    for i,h in enumerate(x for s in meta['scenes'] for x in s['images']):
        assert sha(folder/f'frame-{i+1:02}.png')==h
    assert history['outputs']['7']['text'][0]==(folder/'shots.txt').read_text()
    msgs=history['status']['messages']
    elapsed=(msgs[-1][-1]['timestamp']-msgs[0][-1]['timestamp'])/1000
    return folder,plan,meta,elapsed
def check(k):
    folder,plan,meta,elapsed=board(k)
    shots=plan['result']['shots']
    assert plan['result']['planning']=='per_scene'
    assert all('sail' not in shot['image'].lower() for shot in shots[:3])
    assert any('sail' in shot['image'].lower() for shot in shots[3:])
    assert plan['request']==read(root/'workspace/h3/director/sample.json')
    print(k,folder.name,elapsed,plan['reused'],[s['reused'] for s in meta['scenes']])
    for i in range(3):
        cmd=[root/'bin/h3-story','--export',folder.name]
        if i:cmd+=['--scene',str(i)]
        dest=Path(subprocess.check_output(cmd,text=True).strip())
        nodes={n['id']:n for n in read(dest)['nodes']}
        b=nodes[2]['widgets_values']
        info=nodes[3]['widgets_values']
        assert b[1]==plan['description'] and info[1]==plan['subject']
        for name,v in [('scenes',b[2]),('script',info[2])]:
            assert v==(plan[name].splitlines()[i-1] if i else plan[name])
        assert b[3]==plan['seed']+max(i-1,0)*3 and info[3]==24150+max(i-1,0)*3
    if k=='32c':
        ff('-y','-i',folder/'frame-%02d.png','-vf','scale=448:256,tile=3x2:padding=3','-q:v','2','-frames:v','1',out/'board.jpg')
if __name__=='__main__':
    for k in sys.argv[1:]:check(k)
