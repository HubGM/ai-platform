"""H3 reference-image continuation. One request, shared reference and AV context."""
import importlib
import logging
from h3_local import BASE,REF_MODEL,turbo2_lora

WINDOW,OVERLAP,FPS=158,39,24

def plan(seconds,subject,script,overlap=OVERLAP):
    if overlap not in (22,39):
        raise ValueError("重叠帧数仅支持 22 和 39")
    # Keep the original temporal offsets and line count for both variants.
    window=WINDOW-OVERLAP+overlap
    if seconds not in (30,60) or not subject.strip():
        raise ValueError('请选择 30 秒或 60 秒，并填写共同场景。')
    size=seconds*FPS
    aligned=size+(5-size)%17
    windows=[]
    end=0
    while end<aligned:
        start=max(0,end-overlap)
        visible=end
        end=min(aligned,start+window)
        windows.append(dict(start=start,end=end,visible=visible,hidden=visible-start))
    actions=[x.strip() for x in script.splitlines() if x.strip()]
    if len(actions)==1:actions*=len(windows)
    if len(actions)!=len(windows):
        raise ValueError(f'{seconds} 秒请写 {len(windows)} 行动作与声音，或只写一行贯穿全片。当前有 {len(actions)} 行。')
    prompts=[subject.strip()+'\n'+x for x in actions]
    return dict(duration=seconds,fps=FPS,frames=size,aligned=aligned,window=window,overlap=overlap,
                windows=windows,prompts=prompts)

class LongReference:
    overlap=OVERLAP
    CATEGORY='H3 / 分镜'
    RETURN_TYPES=('VIDEO',)
    FUNCTION='render'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'image':('IMAGE',),
            'duration':(['30 秒','60 秒'],),
            'subject':('STRING',{'multiline':True,'tooltip':'每段共用的参考物、环境、画面风格与声音。'}),
            'script':('STRING',{'multiline':True,'tooltip':'30 秒写 6 行，60 秒写 12 行，或只写一行贯穿全片。每行写一个连续动作及环境声。'}),
            'seed':('INT',{'default':121430,'min':0,'max':4294967295})}}
    async def render(self,image,duration,subject,script,seed):
        from nodes import NODE_CLASS_MAPPINGS as registry
        if image.shape[0]!=1:raise ValueError('请用一张参考图')
        info=plan({'30 秒':30,'60 秒':60}[duration],subject,script,self.overlap)
        client_cls=importlib.import_module(registry['VLLMOmniGenerateVideo'].__module__).VLLMOmniClient
        client=client_cls(BASE,timeout=300,max_poll_duration=10800)
        params=dict(long_video=True,long_video_mode='continuation',continuation_window_frames=info['window'],
                    continuation_overlap_frames=info['overlap'],audio_mode='native',audio_flow_shift=3.,flow_shift=12.)
        sampling=dict(n=1,num_inference_steps=4,seed=seed,guidance_scale=1.,true_cfg_scale=1.,quality='lossless')
        info.update(parameters=params,sampling=sampling,adapter='RefTurbo4',model=REF_MODEL)
        logging.info('H3 RefTurbo4 continuation %s, %s windows, seed %s',duration,len(info['windows']),seed)
        result=await client.generate_video(model=REF_MODEL,prompt=info['prompts'][0],
            width=1344,height=768,num_frames=info['frames'],fps=FPS,
            references={'image_1':image},sampling_params=sampling,model_params=params,
            lora=turbo2_lora('RefTurbo4'),continuation_prompts=info['prompts'],
            preencode_mp4=True,preencode_batch_frames=17)
        result.h3_continuation=info
        return (result,)


class ShortOverlap(LongReference):
    """A shorter AV guide at fixed 119-frame stride for four-step Ref2VA."""
    overlap=22
