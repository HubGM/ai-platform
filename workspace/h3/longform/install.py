from pathlib import Path
import shutil
here=Path(__file__).resolve().parent
nodes=here.parents[2]/'workspace/comfy/ComfyUI-0.48.0/custom_nodes'
story=nodes/'h3_storyboard'
s=(here/'before/story.py').read_text()+"""
from .longform import LongReference
NODE_CLASS_MAPPINGS['H3LongReference']=LongReference
NODE_DISPLAY_NAME_MAPPINGS['H3LongReference']='H3 长片 · 连续画面与原声'
"""
saver=(here/'before/save.py').read_text()
saver=saver.replace('        subprocess.run([ROOT/',"""        if hasattr(video,'h3_continuation'):
            trim_longform(original,video.h3_continuation)
        subprocess.run([ROOT/""")+'\n'+(here/'trim.py').read_text()
for path,text in [(story/'longform.py',(here/'longform.py').read_text()),(story/'__init__.py',s),(nodes/'h3_save/__init__.py',saver)]:
    compile(text,str(path),'exec')
    path.write_text(text)
