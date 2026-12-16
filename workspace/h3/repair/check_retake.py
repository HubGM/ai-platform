"""Confirm that 37 changed exactly one take, preserving every other cached file."""
from pathlib import Path
import hashlib,json,sys,subprocess
root=Path.cwd()
media=root/'outputs/h3/comfyui'
def read(p):
    return json.loads(p.read_text())
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def history(key):
    item=read(root/f'logs/comfy/accept-h3/{key}.history.json')
    assert item['status']['status_str']=='success'
    return item['outputs']
out=media/history(sys.argv[1] if len(sys.argv)>1 else '37')['4']['images'][0]['subfolder']
current=read(out/'shots.json')
info=current['retake']
orig=media/info['source']
previous=read(orig/'shots.json')
report=read(media/'vision'/info['report']/'review.json')
assert digest(orig/'h3.mp4')==report['sha256'] and digest(orig/'shots.json')==report['manifest']
assert out!=orig and current['frames']==previous['frames']
changed=[]
for idx,(before,after) in enumerate(zip(previous['shots'],current['shots'],strict=True),1):
    assert digest(root/after['file'])==after['sha256']
    assert digest(root/before['file'])==before['sha256']
    if idx==info['shot']:
        assert not after['reused'] and before['sha256']!=after['sha256']
        assert after['goal']==before.get('goal',before['spec']['prompt'])
        assert before['spec']['first']!=after['spec']['first'] and after['replacement']['option']==1
        assert before['spec']['last']==after['spec']['last']
        changed.append(idx)
    else:
        assert after==dict(before,reused=True)
assert changed==[info['shot']]
for name in ['h3.mp4','h3-vscode.mp4']:
    p=out/name
    streams=json.loads(subprocess.check_output([root/'bin/ffprobe','-v','error','-show_streams','-of','json',p]))['streams']
    v,a=streams
    assert int(v['nb_frames'])==current['frames'] and v['r_frame_rate']=='24/1'
    assert (v['width'],v['height'])==(1344,768)
    assert abs(float(a['duration'])-current['duration'])<.08 and a['channels']==2
    subprocess.run([root/'bin/ffmpeg','-v','error','-xerror','-threads','4','-i',p,'-map','0','-f','null','-'],check=True)
    print(p,digest(p),v['nb_frames'],a['codec_name'],a['duration'])
print('One new take',info,'of',len(current['shots']))
