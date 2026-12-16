from pathlib import Path
d=Path(__file__).resolve().parent
def load(n):return (d/'before'/n).read_text()
def save(n,s):
    if n.endswith('.py'):compile(s,n,'exec')
    (d/(n+'.new')).write_text(s)
s=load('serve_fl2va_4gpu.sh').replace('  FastH3)', '''  Turbo8)
    model="$root/models/MiniMax-H3/FL2VA"
    adapter=$(python -B "$root/workspace/h3/turbo/ready.py" --full)
    extra=(--task-type fl2va --lora-backend peft --lora-path "$adapter") ;;
  FastH3)''')
save('serve_fl2va_4gpu.sh',s)
s=load('h3_local.py').replace('loaded = None','''TURBO_FILE = str(ROOT/'models/LightX2V-H3-Turbo/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors')
def turbo_lora():
    return dict(name='h3-turbo-8-v12',local_path=TURBO_FILE,scale=1.0)
loaded = None''')
s=s.replace('def _start(model):','def _start(model, turbo=False):').replace('    global child, loaded','''    global child, loaded
    backend='Turbo8' if turbo else Path(model).name
    if turbo:
        result=subprocess.run([ROOT/'envs/comfyui/bin/python','-B',ROOT/'workspace/h3/turbo/ready.py'],capture_output=True,text=True)
        if result.returncode:raise RuntimeError('Turbo 权重未就绪。'+result.stderr[-220:])''')
s=s.replace('loaded != model','loaded != backend').replace('loaded=model','loaded=backend').replace('H3_PARTITION=Path(model).name','H3_PARTITION=backend').replace('"H3 startup",Path(model).name','"H3 startup",backend')
s=s.replace('        needs_ref =', '''        adapter=kwargs.get("lora") or {}
        turbo=adapter.get('local_path')==TURBO_FILE
        if turbo and (model!=MODEL or adapter.get('scale')!=1.0 or (kwargs.get('sampling_params') or {}).get('num_inference_steps')!=8):
            raise ValueError('Turbo v1.2 需要 FL2VA、8 步以及权重系数 1')
        needs_ref =''').replace('asyncio.to_thread(_start, model)','asyncio.to_thread(_start, model, turbo)')
save('h3_local.py',s)
s=load('film.py').replace('class Shots:\n','class Shots:\n    turbo=False\n')
s=s.replace('            key=digest(json.dumps(spec',"""            if self.turbo:
                from h3_local import turbo_lora
                args['lora']=turbo_lora()
                spec['adapter_sha256']='4c94278f9207209c193efd489e89c992d225e3fb3986c3658cf992c1e51f7b39'
            key=digest(json.dumps(spec""")
s+="""

class TurboShots(Shots):
    turbo=True
    @classmethod
    def INPUT_TYPES(cls):
        fields=super().INPUT_TYPES()
        del fields['required']['steps']
        return fields
    async def render(self,plan,reuse):
        return await super().render(plan,8,reuse)

class TurboFrame:
    CATEGORY='H3 / 分镜'
    RETURN_TYPES=('VIDEO',)
    FUNCTION='render'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'first_frame':('IMAGE',),'prompt':('STRING',{'multiline':True}),
                'seed':('INT',{'default':1209,'min':0,'max':4294967295})},'optional':{'last_frame':('IMAGE',)}}
    async def render(self,first_frame,prompt,seed,last_frame=None):
        from nodes import NODE_CLASS_MAPPINGS as registry
        from h3_local import turbo_lora
        if not prompt.strip():raise ValueError('请填写动作和声音提示词')
        sp=registry['VLLMOmniDiffusionSampling']().get_params(seed=seed,n=1,num_inference_steps=8,guidance_scale=1.,true_cfg_scale=1.,vae_use_slicing=False,vae_use_tiling=False)[0]
        mp=registry['VLLMOmniMiniMaxH3Params']().get_params(audio_mode='native',audio_flow_shift=3.,flow_shift=12.,long_video=False,latent_upscale=0.)[0]
        return await registry['VLLMOmniGenerateVideo']().generate(url=BASE,model=MODEL,prompt=prompt,negative_prompt='',width=1344,height=768,fps=24,duration=5.,sampling_params=sp,model_params=mp,first_frame=first_frame,last_frame=last_frame,lora=turbo_lora())
"""
save('film.py',s)
save('__init__.py',load('__init__.py')+"""
from .film import TurboShots,TurboFrame
NODE_CLASS_MAPPINGS.update(H3TurboFrame=TurboFrame,H3TurboShots=TurboShots)
NODE_DISPLAY_NAME_MAPPINGS.update(H3TurboFrame='H3 Turbo · 首帧或首尾帧',H3TurboShots='H3 Turbo · 三镜 8 步')
""")
