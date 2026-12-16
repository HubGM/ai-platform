import json,subprocess,tempfile
from pathlib import Path
ROOT=Path.cwd()
source=ROOT/'workspace/comfy/ComfyUI-0.48.0/custom_nodes/h3_storyboard'
s=(source/'film.py').read_text()
exec(s[s.index('def media('):s.index('class Plan:')])
s=(source/'story.py').read_text()
exec(s[s.index('def join('):s.index('class StoryFilm:')])
f=Path(json.load(open('logs/comfy/accept-h3/27.acceptance.json'))['folder'])/'h3.mp4'
with tempfile.TemporaryDirectory(dir=ROOT/'tmp/storyboard') as d:
    dest=Path(d)/'out.mp4'
    join([f]*4,dest)
    print(media('ffprobe','-show_entries','stream=codec_name,duration,nb_frames','-of','compact',dest).decode())
