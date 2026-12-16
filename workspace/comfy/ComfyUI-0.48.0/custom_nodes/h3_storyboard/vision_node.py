"""Visual review in an isolated GPU process, and one optional H3 take."""
import io as buffers
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
import uuid

import numpy as np
from PIL import Image
import torch
from comfy_api.latest import io, InputImpl
from h3_local import TURBO2
from .film import ROOT, MODEL, digest, inspect, mm, output
from .story import directory, join, prepare_board_gpu
from .cast import assemble
from .turbo2 import FrameFour


class VisionReview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id='H3VisionReview', display_name='H3 角色与动作审片',
            category='H3 / 质检', is_output_node=True,
            inputs=[io.String.Input('film', default='latest', display_name='成片编号',
                       dynamic_prompts=False, tooltip='带角色分镜的成片编号。latest 取最新一份。请先确认 GPU 8 空闲。')],
            outputs=[io.String.Output('审片结果')])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float('nan')

    @classmethod
    def execute(cls, film):
        if not re.fullmatch(r'latest|最新|\d{8}T\d{6}Z-[a-f0-9]{8}',film.strip()):
            raise ValueError('请填写成片编号或 latest')
        base = output()
        logdir = directory(ROOT/'logs/h3/vision')
        log = logdir/(uuid.uuid4().hex+'.log')
        prepare_board_gpu()
        with log.open('x') as fp:
            proc = subprocess.Popen([ROOT/'bin/h3-vision','--',film.strip()], cwd=ROOT,
                                    stdin=subprocess.DEVNULL, stdout=fp, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic()+1200
                while proc.poll() is None:
                    mm.throw_exception_if_processing_interrupted()
                    if time.monotonic()>deadline:
                        raise TimeoutError('审片超时，请查看 '+str(log))
                    time.sleep(.5)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
        if proc.returncode:
            raise RuntimeError('审片失败，请检查成片、GPU 8 和日志 '+str(log)+'\n'+log.read_text()[-360:])
        page = Path(log.read_text().splitlines()[-1])
        folder = page.parent
        if page.resolve()!=page or folder.parent!=base/'vision' or page.name!='review.html' or not page.is_file():
            raise ValueError('报告目录异常')
        summary = (folder/'summary.txt').read_text()+'\n'+str(page)
        images = [dict(filename=p.name,subfolder=str(folder.relative_to(base)),type='output')
                  for p in sorted(folder.glob('still-*.jpg'))]
        return io.NodeOutput(summary,ui={'images':images})


def select_report(name, number):
    base = output()/'vision'
    if name in ('最新','latest'):
        files = [f for f in base.glob('vision-*/review.json') if f.resolve()==f]
        if not files:
            raise ValueError('请先运行 36')
        name = max(files,key=lambda f:f.stat().st_mtime_ns).parent.name
    if not re.fullmatch('vision-[a-f0-9]{12}',name):
        raise ValueError('请填写 36 输出的 vision- 编号')
    path = base/name/'review.json'
    if path.resolve()!=path or not path.is_file():
        raise ValueError('找不到审片报告')
    report = json.loads(path.read_text())
    if report['report']!=name or not re.fullmatch(r'\d{8}T\d{6}Z-[a-f0-9]{8}',report['source']):
        raise ValueError('报告编号或成片编号有误')
    folder = output()/report['source']
    for file, key in [('h3.mp4','sha256'),('shots.json','manifest')]:
        src = folder/file
        if src.resolve()!=src or digest(src.read_bytes())!=report[key]:
            raise ValueError('原片或镜头表已更改，请重新审片')
    info = json.loads((folder/'shots.json').read_text())
    rows = report['rows']
    if (len(rows)!=len(info['shots']) or len(rows) not in (3,6,9,12)
        or any(r['index']!=i+1 for i,r in enumerate(rows))):
        raise ValueError('镜号不匹配')
    if number==0:
        for key in ['动作','外观','机位']:
            number = next((r['index'] for r in rows if r['result'][key]['status']=='异常'),0)
            if number:
                break
        if not number:
            raise ValueError('没有明确异常，未启动 H3。如需另拍，请指定镜号。')
    if not 1<=number<=len(rows):
        raise ValueError('镜号超出范围')
    return report,info,number-1


def frame(board, idx, expected, replacement=None):
    if not re.fullmatch('storyboards/minute-[a-f0-9]{12}',board['folder']):
        raise ValueError('分镜目录异常')
    file = output()/board['folder']/f'frame-{idx+1:02}.png'
    if replacement:
        if not re.fullmatch('set-[a-f0-9]{20}',replacement['set']) or replacement['option'] not in (1,2,3):
            raise ValueError('替换首帧编号无效')
        file = output()/'reframes'/replacement['set']/f"option-{replacement['option']}.png"
        if file.resolve()!=file or digest(file.read_bytes())!=replacement['sha256']:
            raise ValueError('替换首帧校验失败')
    if file.resolve()!=file:
        raise ValueError('请使用本地分镜')
    with Image.open(file) as im:
        if im.size!=(1344,768):
            raise ValueError('首尾帧尺寸异常')
        array = np.array(im.convert('RGB'),dtype=np.float32)/255.
    if expected is not None and digest(array.tobytes())!=expected:
        raise ValueError('分镜画面有变，请检查首尾帧')
    return torch.from_numpy(array).unsqueeze(0)


class Retake(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id='H3Retake',display_name='H3 单镜重拍与合成',category='H3 / 质检',
            inputs=[io.String.Input('report',default='latest',display_name='审片编号',dynamic_prompts=False),
                    io.Int.Input('shot',default=0,min=0,max=12,display_name='镜号',tooltip='0 只选一处明确异常，优先动作，其次外观、机位。'),
                    io.String.Input('motion',default='',multiline=True,dynamic_prompts=False,
                                    display_name='补充要求',placeholder='留空采用审片建议。填写后以此补充原镜头提示。'),
                    io.Int.Input('seed_delta',default=1,min=0,max=999999,display_name='种子增量')],
            outputs=[io.Video.Output('video')])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float('nan')

    @classmethod
    async def execute(cls,report,shot,motion,seed_delta):
        review, info, pos = select_report(report.strip(),shot)
        return await render_take(review,info,pos,motion,seed_delta)


async def render_take(review,info,pos,motion,seed_delta,replacement=None):
    shots = info['shots']
    cache = directory(ROOT/'cache/storyboard/camera-5s')
    clips = []
    for i, item in enumerate(shots):
        mm.throw_exception_if_processing_interrupted()
        clip = ROOT/item['file']
        if (clip.parent!=cache or clip.resolve()!=clip or clip.suffix!='.mp4'
            or digest(clip.read_bytes())!=item['sha256'] or inspect(clip,124)!=124):
            raise ValueError(f'第 {i+1} 镜缓存校验失败，未开始重拍')
        clips.append(clip)
        item['reused'] = i!=pos
    target = shots[pos]
    spec = target['spec']
    if spec['model']!=MODEL or spec['adapter']!=TURBO2['FrameTurbo4'][1] or spec['steps']!=4:
        raise ValueError('仅支持本地 H3 四步分镜短片')
    first = frame(info['board'],pos,spec['first'],target.get('replacement'))
    if replacement:
        if (pos and shots[pos-1]['spec']['last']) or spec['last']:
            raise ValueError('此镜与相邻镜共享端点，请先在独立首帧模式生成素材')
        first = frame(info['board'],pos,None,replacement)
        target['replacement'] = replacement
        spec['first'] = digest(first.contiguous().numpy().tobytes())
    last = frame(info['board'],pos+1,spec['last']) if spec['last'] else None
    goal = target.setdefault('goal',spec['prompt'])
    extra = motion.strip() or review['rows'][pos]['result']['建议']
    if len(extra)>500 or (not extra and not seed_delta):
        raise ValueError('请补充 500 字以内的要求或更换种子')
    spec['seed'] = (spec['seed']+seed_delta)%2**32
    spec['prompt'] = goal+('\n'+extra if extra else '')
    mm.throw_exception_if_processing_interrupted()
    take, = await FrameFour().render(first,spec['prompt'],spec['seed'],last)
    key = digest(json.dumps(spec,sort_keys=True).encode())
    clips[pos] = cache/(key+'-'+uuid.uuid4().hex[:10]+'.mp4')
    with clips[pos].open('xb') as fp:
        fp.write(take.h3_native_mp4)
    if inspect(clips[pos],124)!=124:
        raise ValueError('重拍素材帧数异常')
    info['retake'] = dict(source=review['source'],report=review['report'],shot=pos+1,
                          previous_sha256=target['sha256'],extra=extra,seed_delta=seed_delta)
    if replacement:
        info['retake']['replacement'] = replacement
    target.update(file=str(clips[pos].relative_to(ROOT)),sha256=digest(take.h3_native_mp4))
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        parts = []
        for i in range(0,len(shots),3):
            mm.throw_exception_if_processing_interrupted()
            part = Path(tmp)/f'{i}.mp4'
            assemble(clips[i:i+3],part,bool(info['video_overlap_frames']))
            parts.append(part)
        dest = parts[0]
        if len(parts)>1:
            dest = Path(tmp)/'joined.mp4'
            join(parts,dest)
        payload = dest.read_bytes()
    video = InputImpl.VideoFromFile(buffers.BytesIO(payload))
    video.h3_native_mp4 = payload
    video.h3_shots = info
    return io.NodeOutput(video)
