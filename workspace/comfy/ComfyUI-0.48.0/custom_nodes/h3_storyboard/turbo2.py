"""H3 local presets, with a dedicated server per adapter and task."""
from h3_local import BASE,MODEL,REF_MODEL,turbo2_lora

def fields():
    return dict(prompt=('STRING',{'multiline':True,'default':''}),
                seed=('INT',{'default':1209,'min':0,'max':4294967295}))

async def generate(key,prompt,seed,audio_mode,**media):
    from nodes import NODE_CLASS_MAPPINGS as nodes
    if not prompt.strip():
        raise ValueError('请填写画面动作和声音提示词')
    steps=int(key[-1])
    sampling=nodes['VLLMOmniDiffusionSampling']().get_params(
        seed=seed,n=1,num_inference_steps=steps,guidance_scale=1.,true_cfg_scale=1.,
        vae_use_slicing=False,vae_use_tiling=False)[0]
    params=nodes['VLLMOmniMiniMaxH3Params']().get_params(
        audio_mode=audio_mode,audio_flow_shift=3.,flow_shift=12. if key=='RefTurbo4' else 6.,
        long_video=False,latent_upscale=0.)[0]
    return await nodes['VLLMOmniGenerateVideo']().generate(
        url=BASE,model=REF_MODEL if 'references' in media else MODEL,
        prompt=prompt,negative_prompt='',width=1344,height=768,fps=24,duration=5.,
        sampling_params=sampling,model_params=params,lora=turbo2_lora(key),**media)

class ReferenceTurbo:
    CATEGORY='H3 / 分镜'
    RETURN_TYPES=('VIDEO',)
    FUNCTION='render'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':dict(references=('VIDEO_REFERENCES',),
          preset=(['8 步','4 步'],{'tooltip':'切换步数会换适配器并重新加载，建议同一档连续生成。'}),
          audio_mode=(['native','lock_source'],{'tooltip':'native 生成新声音。lock_source 需接入音频。'}),
          **fields())}
    async def render(self,references,preset,audio_mode,prompt,seed):
        if not references:raise ValueError('请提供参考图片或视频')
        if audio_mode=='lock_source' and not any(k.startswith('audio_') for k in references):
            raise ValueError('请连接音频或改用 native 生成声音')
        key={'8 步':'RefTurbo8','4 步':'RefTurbo4'}[preset]
        return await generate(key,prompt,seed,audio_mode,references=references)

class FrameFour:
    CATEGORY='H3 / 分镜'
    RETURN_TYPES=('VIDEO',)
    FUNCTION='render'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':dict(first_frame=('IMAGE',),**fields()),'optional':{'last_frame':('IMAGE',)}}
    async def render(self,first_frame,prompt,seed,last_frame=None):
        return await generate('FrameTurbo4',prompt,seed,'native',first_frame=first_frame,last_frame=last_frame)
