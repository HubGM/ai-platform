from pathlib import Path
here=Path(__file__).resolve().parent
c=here.parents[2]/'workspace/comfy/ComfyUI-0.48.0/custom_nodes'
story=c/'h3_storyboard'
f=story/'__init__.py'
s=f.read_text()
if 'H3FixedShots' not in s:
    s+="""
from .locked import FixedShots
NODE_CLASS_MAPPINGS['H3FixedShots']=FixedShots
NODE_DISPLAY_NAME_MAPPINGS['H3FixedShots']='H3 三机位 · 固定首尾构图'
"""
save=c/'h3_save/__init__.py'
t=save.read_text()
if 'h3_shots' not in t:
    t=t.replace("        if hasattr(video,'h3_continuation'):", """        if hasattr(video,'h3_shots'):
            (folder/'shots.json').write_text(json.dumps(video.h3_shots,ensure_ascii=False,indent=2))
        if hasattr(video,'h3_continuation'):""")
for dest,source in [(story/'locked.py',(here/'locked.py').read_text()),(f,s),(save,t)]:
    compile(source,str(dest),'exec')
    dest.write_text(source)
