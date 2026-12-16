"""Generate keyframes in a short-lived, isolated GPU process, then feed ComfyUI CPU tensors."""
import datetime,json,os,subprocess,uuid
from pathlib import Path
import numpy as np
from PIL import Image
import torch,folder_paths,comfy.model_management
from h3_local import ROOT

class KleinStory:
    CATEGORY='H3 / 分镜'
    RETURN_TYPES=('IMAGE','IMAGE','IMAGE')
    RETURN_NAMES=('首帧','第二张','尾帧')
    FUNCTION='create'
    OUTPUT_NODE=True
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'scene':('STRING',{'multiline':True,'default':'','tooltip':'首张分镜。描述主体、场景、光线和构图。'}),
            'next_scene':('STRING',{'multiline':True,'default':'','tooltip':'第二张的变化，留空则跳过。'}),
            'final_scene':('STRING',{'multiline':True,'default':'','tooltip':'第三张的变化，留空则跳过。后续分镜都参考第一张。'}),
            'seed':('INT',{'default':121307,'min':0,'max':4294967295}),
            'size':(['1344x768','768x1344','1024x1024'],),
            'gpu':(['7','2'],{'tooltip':'仅在分配给你的空闲 GPU 上运行。'})},
            'hidden':{'prompt':'PROMPT','extra_pnginfo':'EXTRA_PNGINFO'}}
    def create(self,scene,next_scene,final_scene,seed,size,gpu,prompt=None,extra_pnginfo=None):
        prompts=[scene.strip()]+[s.strip() for s in (next_scene,final_scene) if s.strip()]
        if not prompts[0]:raise ValueError('请填写首张分镜提示词')
        output=Path(folder_paths.get_output_directory()).resolve()
        if output!=ROOT/'outputs/h3/comfyui' or output.stat().st_dev==os.stat('/').st_dev:
            raise RuntimeError('请使用本项目数据盘输出目录')
        state=json.loads((ROOT/'logs/storyboard/status.json').read_text())
        if state['state']!='complete':raise RuntimeError('图片模型正在下载，进度见 bin/storyboard-status')
        folder=output/'storyboards'/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
        if not folder.resolve().is_relative_to(output):raise RuntimeError('非法输出路径')
        folder.mkdir(parents=True,mode=0o700)
        def save(name,obj):
            (folder/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
        save('request.json',dict(prompts=prompts,seed=seed,size=size,gpu=gpu))
        save('api.json',{'prompt':prompt,'extra_data':{'extra_pnginfo':extra_pnginfo or {}}})
        if (extra_pnginfo or {}).get('workflow'):save('workflow.json',extra_pnginfo['workflow'])
        cache=ROOT/'cache/storyboard'
        tmp=ROOT/'tmp/storyboard'
        env=dict(PATH=str(ROOT/'envs/storyboard/bin')+':/usr/bin:/bin',HOME=str(cache),
                 LANG='C.UTF-8',LC_ALL='C.UTF-8',HF_HOME=str(cache/'hf'),HF_HUB_OFFLINE='1',
                 HF_HUB_DISABLE_TELEMETRY='1',TRANSFORMERS_OFFLINE='1',
                 XDG_CACHE_HOME=str(cache),TORCH_HOME=str(cache/'torch'),CUDA_CACHE_PATH=str(cache/'cuda'),
                 TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),TRITON_CACHE_DIR=str(cache/'triton'),
                 OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',TMPDIR=str(tmp),TEMP=str(tmp),TMP=str(tmp))
        cmd=[ROOT/'envs/storyboard/bin/python','-I','-B','-u',ROOT/'workspace/storyboard/worker.py',folder]
        log=folder/'worker.log'
        with log.open('w') as stream:
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            try:
                while proc.poll() is None:
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    try:proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:pass
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
        if proc.returncode:
            raise RuntimeError('图片推理失败，日志 '+str(log)+'\n'+log.read_text()[-480:])
        res=json.loads((folder/'result.json').read_text())
        frames=[];gallery=[]
        for item in res['frames']:
            with Image.open(folder/item['filename']) as im:
                frames.append(torch.from_numpy(np.array(im.convert('RGB'),dtype=np.float32)/255.).unsqueeze(0))
            gallery.append(dict(filename=item['filename'],subfolder=str(folder.relative_to(output)),type='output'))
        return {'ui':{'images':gallery},'result':(frames[0],frames[min(1,len(frames)-1)],frames[-1])}

NODE_CLASS_MAPPINGS={'KleinStory':KleinStory}
NODE_DISPLAY_NAME_MAPPINGS={'KleinStory':'FLUX.2 Klein · 分镜图'}

from .film import Plan, Shots, Cut
NODE_CLASS_MAPPINGS.update(H3ShotPlan=Plan,H3ThreeShots=Shots,H3ShortCut=Cut)
NODE_DISPLAY_NAME_MAPPINGS.update(H3ShotPlan='剧本与分镜',H3ThreeShots='H3 逐镜生成',H3ShortCut='三镜剪辑与有声预览')

from .film import TurboShots,TurboFrame
NODE_CLASS_MAPPINGS.update(H3TurboFrame=TurboFrame,H3TurboShots=TurboShots)
NODE_DISPLAY_NAME_MAPPINGS.update(H3TurboFrame='H3 Turbo · 首帧或首尾帧',H3TurboShots='H3 Turbo · 三镜 8 步')

from .turbo2 import ReferenceTurbo, FrameFour
NODE_CLASS_MAPPINGS.update(H3ReferenceTurbo=ReferenceTurbo,H3FrameFour=FrameFour)
NODE_DISPLAY_NAME_MAPPINGS.update(H3ReferenceTurbo='H3 Turbo · 参考素材',H3FrameFour='H3 Turbo · 4 步首帧或首尾帧')

from .longform import LongReference
NODE_CLASS_MAPPINGS['H3LongReference']=LongReference
NODE_DISPLAY_NAME_MAPPINGS['H3LongReference']='H3 长片 · 连续画面与原声'

from .locked import FixedShots
NODE_CLASS_MAPPINGS['H3FixedShots']=FixedShots
NODE_DISPLAY_NAME_MAPPINGS['H3FixedShots']='H3 三机位 · 固定首尾构图'

from .longform import ShortOverlap
NODE_CLASS_MAPPINGS['H3ShortOverlap']=ShortOverlap
NODE_DISPLAY_NAME_MAPPINGS['H3ShortOverlap']='H3 长片 · 22 帧重叠'

from .locked import SingleView
NODE_CLASS_MAPPINGS['H3SingleView']=SingleView
NODE_DISPLAY_NAME_MAPPINGS['H3SingleView']='H3 单机位 · 每段首尾约束'

from .cast import CameraStory
NODE_CLASS_MAPPINGS['H3CameraStory']=CameraStory
NODE_DISPLAY_NAME_MAPPINGS['H3CameraStory']='H3 三镜 · 运镜与人物衔接'

from .story import CharacterBoard,StoryFilm
NODE_CLASS_MAPPINGS.update(H3CharacterBoard=CharacterBoard,H3StoryFilm=StoryFilm)
NODE_DISPLAY_NAME_MAPPINGS.update(H3CharacterBoard='H3 角色库与自动分镜',H3StoryFilm='H3 多场景有声短片')

from .director import Director
NODE_CLASS_MAPPINGS['H3Director']=Director
NODE_DISPLAY_NAME_MAPPINGS['H3Director']='H3 故事拆镜与角色分镜'

from .quality_node import QualityReview
NODE_CLASS_MAPPINGS['H3QualityReview']=QualityReview
NODE_DISPLAY_NAME_MAPPINGS['H3QualityReview']='H3 素材检查'

from .vision_node import VisionReview, Retake
NODE_CLASS_MAPPINGS.update(H3VisionReview=VisionReview, H3Retake=Retake)
NODE_DISPLAY_NAME_MAPPINGS.update(H3VisionReview='H3 角色与动作审片', H3Retake='H3 单镜重拍与合成')

from .repair_node import SmartRepair, QuietAudio, CompareTakes
NODE_CLASS_MAPPINGS.update(H3SmartRepair=SmartRepair,H3QuietAudio=QuietAudio,H3CompareTakes=CompareTakes)
NODE_DISPLAY_NAME_MAPPINGS.update(H3SmartRepair='H3 按问题重拍',H3QuietAudio='H3 低音量修复',H3CompareTakes='H3 重拍版本对照')
