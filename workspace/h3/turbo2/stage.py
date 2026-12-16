from ready import *
here=Path(__file__).resolve().parent
def read(name):return (here/'before'/name).read_text()
def save(name,s):
    if name.endswith('.py'):compile(s,name,'exec')
    (here/(name+'.new')).write_text(s)
s=read('h3_local.py').replace('import asyncio','import asyncio\nimport runpy')
s=s.replace('loaded = None\nPASSWORD',"""TURBO2_CHECK = ROOT/'workspace/h3/turbo2/ready.py'
TURBO2 = runpy.run_path(str(TURBO2_CHECK))['adapters']
def turbo2_lora(key):
    path=ROOT/'models/LightX2V-H3-Turbo'/TURBO2[key][0]
    return dict(name=key,local_path=str(path),scale=1.0)
loaded = None
PASSWORD""")
s=s.replace('def _start(model, turbo=False):','def _start(model, turbo=False, profile=None):').replace("backend='Turbo8' if turbo else Path(model).name","""backend=profile or ('Turbo8' if turbo else Path(model).name)
    if profile:
        result=subprocess.run([ROOT/'envs/comfyui/bin/python','-B',TURBO2_CHECK,profile],capture_output=True,text=True)
        if result.returncode:raise RuntimeError('适配器未就绪，请检查 logs/h3/turbo2 下的校验记录。')""")
s=s.replace('        needs_ref = kwargs.get',"""        profile=next((k for k in TURBO2 if adapter.get('local_path')==turbo2_lora(k)['local_path']),None)
        if profile:
            expected=REF_MODEL if profile.startswith('Ref') else MODEL
            if model!=expected or adapter.get('scale')!=1.0 or (kwargs.get('sampling_params') or {}).get('num_inference_steps')!=int(profile[-1]):
                raise ValueError('Turbo 模型分区、权重或采样步数不匹配')
        needs_ref = kwargs.get""").replace('_start, model, turbo)','_start, model, turbo, profile)')
assert 'TURBO2 =' in s and 'profile=next' in s
save('h3_local.py',s)
s=read('serve_fl2va_4gpu.sh').replace('  numa0) selected=', '  lab0123) selected=0,1,2,3; ordered=0,2,1,3; node=0 ;;\n  numa0) selected=')
s=s.replace('  Turbo8)', '''  RefTurbo4|RefTurbo8|FrameTurbo4)
    if [[ "$H3_PARTITION" == RefTurbo* ]]; then
      model="$root/models/MiniMax-H3/Ref2VA"
      task=ref2va
      python -B "$root/workspace/h3/ref2va_ready.py"
    else
      model="$root/models/MiniMax-H3/FL2VA"
      task=fl2va
    fi
    adapter=$(python -B "$root/workspace/h3/turbo2/ready.py" "$H3_PARTITION" --full)
    extra=(--task-type "$task" --lora-backend peft --lora-path "$adapter") ;;
  Turbo8)''')
save('serve_fl2va_4gpu.sh',s)
s=read('h3-comfy').replace('numa0|numa1)', 'numa0|numa1|lab0123)')
save('h3-comfy',s)
s=read('__init__.py')+"""
from .turbo2 import ReferenceTurbo, FrameFour
NODE_CLASS_MAPPINGS.update(H3ReferenceTurbo=ReferenceTurbo,H3FrameFour=FrameFour)
NODE_DISPLAY_NAME_MAPPINGS.update(H3ReferenceTurbo='H3 Turbo · 参考素材',H3FrameFour='H3 Turbo · 4 步首帧或首尾帧')
"""
save('__init__.py',s)
