from pathlib import Path
import json,subprocess,uuid,tempfile
ROOT=Path.cwd()
mod=ROOT/'workspace/comfy/ComfyUI-0.48.0/custom_nodes/h3_storyboard'
s=(mod/'film.py').read_text()
exec(s[s.index('def media('):s.index('class Plan:')])
s=(ROOT/'workspace/h3/steady/locked.py').read_text()
exec(s[s.index('def assemble('):s.index('class FixedShots')])
paths=sorted((ROOT/'cache/storyboard/fixed-10s').glob('*.mp4'))[:6]
with tempfile.TemporaryDirectory(dir=ROOT/'tmp/longform') as t:
    for n in [3,6]:
        target=Path(t)/f'test{n}.mp4'
        assemble(paths[:n],target,True)
        print(media('ffprobe','-show_entries','stream=codec_name,duration,nb_frames','-of','compact',target).decode(),flush=True)
