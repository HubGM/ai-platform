from pathlib import Path
import subprocess
root=Path.cwd()
dest=root/'outputs/h3/experiments/repair-20261216'
media=root/'outputs/h3/comfyui'
args=[]
for job in ('20261215T170004Z-ebbe9386','20261216T053251Z-fa0b3205',(root/'logs/h3/repair/new.id').read_text().strip()):
    args+=['-threads','2','-ss','25','-t','5','-i',media/job/'h3-vscode.mp4']
def run(*a):
    subprocess.run([root/'bin/ffmpeg','-nostdin','-v','error','-y',*a],check=True)
path=dest/'versions.mp4'
run(*args,'-filter_complex_threads','3','-filter_complex',
    ''.join(f'[{i}:v]scale=672:384,setsar=1[v{i}];' for i in range(3))+'[v0][v1][v2]hstack=inputs=3[v]',
    '-map','[v]','-map','2:a:0','-t','5','-c:v','libx264','-crf','17','-threads','4','-preset','veryfast',
    '-pix_fmt','yuv420p','-c:a','libmp3lame','-b:a','192k','-movflags','+faststart',path)
run('-i',path,'-vf','fps=1,scale=1134:216,tile=1x5','-frames:v','1','-q:v','2',dest/'versions.jpg')
run('-i',path,'-vf','select=eq(n\\,64),scale=1344:256','-frames:v','1','-q:v','2',dest/'preview.jpg')
