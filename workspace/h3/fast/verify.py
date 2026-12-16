"""Compare warm and cold runs from workflows 01 and 11 on the lab server."""
import json,sys,base64,subprocess,hashlib,re,statistics,html
from pathlib import Path
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'tmp/comfy'))
from check import call,parse
log=root/'logs/h3/fast'
def read(f):return json.loads(f.read_text())
def ff(*args):return subprocess.check_output([root/'bin/ffmpeg','-nostdin','-hide_banner','-nostats','-threads','3',*args],stderr=subprocess.STDOUT,text=True)
def probe(f):
    streams=json.loads(subprocess.check_output([root/'bin/ffprobe','-v','error','-of','json','-show_entries','stream=codec_type,codec_name,width,height,channels,sample_rate,nb_frames,duration,r_frame_rate',f]))['streams']
    v=next(x for x in streams if x['codec_type']=='video')
    a=next(x for x in streams if x['codec_type']=='audio')
    assert (v['width'],v['height'],v['r_frame_rate'])==(1344,768,'24/1') and a['channels']==2
    assert abs(float(v['duration'])-float(a['duration']))<.10
    ff('-v','error','-xerror','-i',f,'-map','0','-f','null','-')
    l=ff('-i',f,'-vn','-af','ebur128=peak=true','-f','null','-')
    db=float(re.findall(r'I:\s+([-0-9.]+) LUFS',l)[-1])
    assert db>-70
    h=ff('-v','error','-i',f,'-map','0:v:0','-c:v','copy','-f','hash','-hash','sha256','-').strip()
    return dict(video=v,audio=a,video_hash=h,lufs=db)
def validate(label):
    info=read(log/label/'result.json')
    d=root/info['output']
    req=read(d/'api.json')['prompt']
    assert call('/api/jobs/'+info['prompt_id'])['status']=='completed'
    assert req['1']['inputs']['seed']==1209
    assert req['1']['inputs']['num_inference_steps']==info['steps']
    if info['steps']==4:
        assert req['5']['inputs']==dict(url='http://127.0.0.1:8091/v1',model='FastH3',variant='Preview',enabled=True)
        del req['5'],req['3']['inputs']['fast_h3']
        req['1']['inputs']['num_inference_steps']=50
    assert req==read(root/'workspace/comfy/01-api.json')['prompt']
    for fn,tag in [('h3.mp4','raw'),('h3-vscode.mp4','preview')]:
        src=d/fn
        info[tag]=probe(src)
        assert call('/api/view?'+parse.urlencode(dict(type='output',subfolder=d.name,filename=fn)))==src.read_bytes()
    assert info['raw']['video_hash']==info['preview']['video_hash']
    assert hashlib.sha256((d/'h3.mp4').read_bytes()).hexdigest()==info['sha256']
    ff('-v','error','-y','-i',d/'h3.mp4','-vf','fps=1,scale=252:144,tile=5x1:padding=3:color=white','-frames:v','1',log/label/'frames.jpg')
    (log/label/'checks.json').write_text(json.dumps(info,indent=2))
    print(label,info['workflow_s'],info['engine_s'],info['raw']['video']['nb_frames'],info['raw']['lufs'],info['preview']['lufs'])
    return info
if __name__=='__main__':
    for label in sys.argv[1:]:validate(label)
