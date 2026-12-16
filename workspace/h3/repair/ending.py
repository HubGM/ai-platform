"""A separate editorial cut of the two verified H3 masters, preserving original sound."""
import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[3]
media=root/'outputs/h3/comfyui'
out=root/'outputs/h3/experiments/repair-20261216'
def ff(*args):
    return subprocess.check_output([root/'bin/ffmpeg','-v','error','-nostdin','-n',*args])
def stream(path,key):
    return ff('-i',path,'-map',key,'-c','copy','-f','hash','-hash','sha256','-').decode().strip()
original=media/'20261215T170004Z-ebbe9386/h3.mp4'
aerial=media/'20261216T075009Z-003ab621/h3.mp4'
dest=out/'fog-lifts.mp4'
preview=out/'fog-lifts-vscode.mp4'
if not dest.exists():
    ff('-threads','4','-i',original,'-threads','3','-i',aerial,'-filter_complex_threads','2',
       '-filter_complex','[0:v]trim=end_frame=630,setpts=N/(24*TB)[smile];[1:v]trim=start_frame=600:end_frame=690,setpts=N/(24*TB)[wide];[smile][wide]concat=n=2:v=1:a=0[v]',
       '-map','[v]','-map','0:a:0','-r','24','-c:v','libx264','-preset','fast','-threads','6','-crf','15',
       '-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',dest)
if not preview.exists():
    ff('-threads','3','-i',dest,'-c:v','copy','-af','loudnorm=I=-18:TP=-2:LRA=7,aresample=48000',
       '-c:a','libmp3lame','-b:a','192k','-movflags','+faststart',preview)
assert stream(dest,'0:a:0')==stream(original,'0:a:0')
assert stream(dest,'0:v:0')==stream(preview,'0:v:0')
for file in (dest,preview):
    info=json.loads(subprocess.check_output([root/'bin/ffprobe','-v','error','-show_streams','-of','json',file]))['streams']
    v,a=info
    assert int(v['nb_frames'])==720 and v['r_frame_rate']=='24/1' and abs(float(a['duration'])-30)<.08
    ff('-xerror','-threads','3','-i',file,'-map','0','-f','null','-')
    print(file,v['nb_frames'],a['codec_name'],a['duration'])
sys_path=root/'workspace/h3/review'
import sys
sys.path.insert(0,str(sys_path))
from metrics import video_stats
stats=video_stats(dest,dict(fps=24,frames=720,shots=[dict(start_frame=i) for i in (0,120,240,360,480,600,630)]))
stats.update(sources=[dict(source=original.parent.name,frames=[0,630]),dict(source=aerial.parent.name,frames=[600,690])],
             audio=stream(dest,'0:a:0'))
(out/'cut.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2))
print(stats['issues'],[r['flags'] for r in stats['rows']])
