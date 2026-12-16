from pathlib import Path
import json,subprocess
root=Path.cwd()
out=root/'outputs/h3/experiments/vision-20261216'
media=root/'outputs/h3/comfyui'
def run(*args):
    subprocess.run([root/'bin/ffmpeg','-v','error','-nostdin','-y',*args],check=True)
for trial in ('37','37-auto'):
    job=json.loads((root/f'logs/comfy/accept-h3/{trial}.history.json').read_text())
    new=media/job['outputs']['4']['images'][0]['subfolder']
    info=json.loads((new/'shots.json').read_text())['retake']
    num=info['shot']
    source=media/info['source']
    start=str(5*(num-1))
    clip=out/f'compare-{num}.mp4'
    args=[]
    for p in [source,new]:
        args+=['-threads','3','-ss',start,'-t','5','-i',p/'h3-vscode.mp4']
    run(*args,'-filter_complex_threads','2','-filter_complex',
        '[0:v]scale=840:480,setsar=1[a];[1:v]scale=840:480,setsar=1[b];[a][b]hstack=inputs=2[v]',
        '-map','[v]','-map','1:a','-c:v','libx264','-threads','4','-crf','17','-preset','veryfast',
        '-pix_fmt','yuv420p','-c:a','libmp3lame','-b:a','192k','-t','5','-movflags','+faststart',clip)
    run('-threads','2','-i',clip,'-vf','fps=1,scale=700:200,tile=1x5','-q:v','2','-frames:v','1',out/f'compare-{num}.jpg')
    run('-threads','3','-xerror','-i',clip,'-map','0','-f','null','-')
    print(clip,new)
