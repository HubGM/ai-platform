from pathlib import Path
import json,subprocess,tempfile
ROOT=Path.cwd()
here=Path(__file__).resolve().parent
src=(ROOT/'workspace/comfy/ComfyUI-0.48.0/custom_nodes/h3_storyboard/film.py').read_text()
exec(src[src.index('def media('):src.index('class Plan:')])
s=(here/'cast.py').read_text()
exec(s[s.index('def assemble('):s.index('class CameraStory:')])
paths=[Path(json.loads((ROOT/f'logs/comfy/accept-h3/{k}.acceptance.json').read_text())['folder'])/'h3.mp4' for k in (18,19,18)]
with tempfile.TemporaryDirectory(dir=ROOT/'tmp/longform') as t:
    dest=Path(t)/'test.mp4'
    assemble(paths,dest,False)
    print(media('ffprobe','-show_entries','stream=codec_name,duration,nb_frames','-of','compact',dest).decode())
