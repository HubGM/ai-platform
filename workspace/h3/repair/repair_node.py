"""Local first-frame repair, audio processing and comparison."""
import io as buffers
import json
import re
import subprocess
import tempfile
import time
import uuid
from comfy_api.latest import io, InputImpl
from .film import ROOT, digest, mm, output
from .story import directory, prepare_board_gpu
from .vision_node import render_take, select_report


def run(cmd):
    log = directory(ROOT/'logs/h3/repair')/(uuid.uuid4().hex+'.log')
    with log.open('x') as fp:
        proc = subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=fp,stderr=subprocess.STDOUT)
        try:
            end = time.monotonic()+900
            while proc.poll() is None:
                mm.throw_exception_if_processing_interrupted()
                if time.monotonic()>end:
                    raise TimeoutError('操作超时，请检查 '+str(log))
                time.sleep(.4)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    if proc.returncode:
        raise RuntimeError('请查看 '+str(log)+'\n'+log.read_text()[-350:])
    return log.read_text().strip().splitlines()[-1]


class SmartRepair(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='H3SmartRepair',display_name='H3 按问题重拍',category='H3 / 质检',
            inputs=[
                io.String.Input('report',default='latest',display_name='36 审片编号',dynamic_prompts=False),
                io.Int.Input('shot',default=0,min=0,max=12,display_name='镜号 · 0 自动'),
                io.Combo.Input('mode',options=['自动','重画首帧','只改动作'],display_name='修复方式'),
                io.String.Input('composition',default='',multiline=True,dynamic_prompts=False,
                                display_name='首帧构图',placeholder='留空按原镜头要求。构图或外观问题会产生三张候选。'),
                io.Int.Input('option',default=0,min=0,max=3,display_name='候选 · 0 模型选择'),
                io.Int.Input('image_seed',default=62191,min=0,max=4294967293,display_name='候选起始种子'),
                io.String.Input('motion',default='',multiline=True,dynamic_prompts=False,
                                display_name='视频补充要求',placeholder='留空采纳审片建议')],
            outputs=[io.Video.Output('video')])

    @classmethod
    def fingerprint_inputs(cls,**kwargs):
        return float('nan')

    @classmethod
    async def execute(cls,report,shot,mode,composition,option,image_seed,motion):
        review,info,pos=select_report(report.strip(),shot)
        result=review['rows'][pos]['result']
        if mode=='自动':
            if any(result[k]['status']=='异常' for k in ['外观','机位']):
                mode='重画首帧'
            elif result['动作']['status']=='异常':
                mode='只改动作'
            else:
                raise ValueError('未发现明确问题，请手动指定修复方式')
        if mode=='只改动作':
            return await render_take(review,info,pos,motion,1)
        if mode!='重画首帧' or option not in (0,1,2,3):
            raise ValueError('请选择修复方式和候选编号')
        if info['shots'][pos]['spec']['last'] or (pos and info['shots'][pos-1]['spec']['last']):
            raise ValueError('请使用独立首帧的镜头或选择只改动作，避免影响相邻镜头')
        prepare_board_gpu()
        name=run([ROOT/'bin/h3-reframe',review['source'],str(pos+1),'--extra='+composition.strip(),'--seed',str(image_seed)])
        if not re.fullmatch('set-[a-f0-9]{20}',name):
            raise ValueError('未生成首帧候选')
        folder=output()/'reframes'/name
        file=folder/'set.json'
        if file.resolve()!=file:
            raise ValueError('候选路径异常')
        data=json.loads(file.read_text())
        req=data['request']
        if req['manifest']!=review['manifest'] or req['film']!=review['source'] or req['shot']!=pos+1:
            raise ValueError('候选和成片不匹配')
        choice=option or int(run([ROOT/'bin/h3-pick-frame',name]))
        if choice not in (1,2,3):
            raise ValueError('模型未选出合适的首帧，请检查 '+str(folder)+' 并调整构图或指定候选')
        candidate=dict(set=name,option=choice,sha256=data['options'][choice-1]['sha256'],
                       automatic=not option,seed=req['seed']+choice-1)
        mm.throw_exception_if_processing_interrupted()
        return await render_take(review,info,pos,motion,1,candidate)


class QuietAudio(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='H3QuietAudio',display_name='H3 低音量修复',category='H3 / 质检',
            inputs=[io.String.Input('film',default='latest',display_name='成片编号',dynamic_prompts=False),
                    io.Int.Input('gain',default=12,min=1,max=18,display_name='增益上限 dB')],
            outputs=[io.Video.Output('video')])

    @classmethod
    def execute(cls,film,gain):
        with tempfile.TemporaryDirectory(dir=directory(ROOT/'tmp/storyboard')) as tmp:
            path=ROOT/'workspace/h3/repair/audio_fix.py'
            run([ROOT/'envs/comfyui/bin/python','-B','-I',path,'--',film.strip(),str(gain),tmp])
            payload=(ROOT/tmp/'candidate.mp4').read_bytes()
        video=InputImpl.VideoFromFile(buffers.BytesIO(payload))
        video.h3_native_mp4=payload
        return io.NodeOutput(video)


class CompareTakes(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='H3CompareTakes',display_name='H3 重拍版本对照',category='H3 / 质检',is_output_node=True,
            inputs=[io.String.Input('film',default='latest',display_name='重拍版成片编号',dynamic_prompts=False,
                                    tooltip='先用 36 审核新片，自动收集同源、同镜号的已审版本。')],
            outputs=[io.String.Output('版本对照')])

    @classmethod
    def fingerprint_inputs(cls,**kwargs):
        return float('nan')

    @classmethod
    def execute(cls,film):
        name=run([ROOT/'envs/comfyui/bin/python','-B','-I',ROOT/'workspace/h3/repair/compare.py','--',film.strip()])
        folder=output()/'comparisons'/name
        if not re.fullmatch('compare-[0-9a-f]{12}',name) or folder.resolve()!=folder:
            raise ValueError('请检查对照报告路径')
        images=[dict(filename=f.name,subfolder=str(folder.relative_to(output())),type='output')
                for f in sorted(folder.glob('*.jpg'))]
        return io.NodeOutput((folder/'summary.txt').read_text()+'\n'+str(folder/'index.html'),ui={'images':images})
