"""Local text planning, reviewed boards and independent H3 camera shots."""
import json
import os
import re
import uuid
import time

from comfy_api.latest import io
from .story import ROOT, CharacterBoard, directory, encode, digest, output, prepare_board_gpu, run_worker, save

Board = io.Custom("H3_BOARD")


def plan_shots(request):
    worker = ROOT / 'workspace/storyboard/director_worker.py'
    key = encode([request, digest(worker.read_bytes())])
    cache = directory(ROOT / 'cache/storyboard/direction') / (key + '.json')
    if cache.is_file() and not cache.is_symlink():
        record = json.loads(cache.read_text())
        if record['request'] == request and record['checksum'] == encode(record['result']):
            return record['result'], True
    if os.getenv('H3_GPU_GROUP') not in ('numa1', 'pair89'):
        raise ValueError('剧本规划需要含 GPU 8 的分组')
    prepare_board_gpu()
    job = directory(ROOT / 'tmp/storyboard' / ('direction-' + uuid.uuid4().hex))
    result = run_worker(job, request, planning=True)
    # Allow the last GPU utilization sample to expire before the image worker checks idle().
    time.sleep(2)
    if len(result['shots']) != request['count'] * 3:
        raise ValueError('返回的镜头数量不完整，请调整故事')
    save(cache, dict(request=request, result=result, checksum=encode(result)))
    return result, False


def format_shots(shots):
    scenes, script, review = [], [], []
    for i in range(0, len(shots), 3):
        group = shots[i:i+3]
        scenes.append(' | '.join(s['image'] for s in group))
        motion = []
        for j, s in enumerate(group):
            text = f"{s['camera']}，{s['action']} {s['audio']}"
            motion.append(text)
            start = (i+j)*5
            review.append(f"{start:02}–{start+5:02} 秒  {text}")
        script.append(' | '.join(motion))
        review.append('')
    return '\n'.join(scenes), '\n'.join(script), '\n'.join(review)


class Director(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id='H3Director', display_name='H3 故事拆镜与角色分镜', category='H3 / 分镜',
            is_output_node=True,
            inputs=[
                io.Image.Input('reference', display_name='角色主图'),
                io.Image.Input('profile', display_name='第二角度', optional=True),
                io.String.Input('name', display_name='角色名', default='守塔人'),
                io.String.Input('role', display_name='固定外观', multiline=True, dynamic_prompts=False),
                io.String.Input('story', display_name='中文故事', multiline=True, dynamic_prompts=False),
                io.Int.Input('count', display_name='场数 · 每场 15 秒', default=2, min=1, max=4),
                io.Int.Input('seed', display_name='分镜种子', default=14502, min=0, max=4294967295, control_after_generate=False),
                io.Boolean.Input('reuse', display_name='复用分镜', default=True),
            ],
            outputs=[Board.Output('角色分镜'), io.String.Output('人物与声场'), io.String.Output('三镜动作'), io.String.Output('镜头表')])

    @classmethod
    def execute(cls, reference, name, role, story, count, seed, reuse, profile=None):
        name, role, story = name.strip(), role.strip(), story.strip()
        if not re.fullmatch(r'[\w-]{1,40}', name) or not 1 <= len(role) <= 300 or not 1 <= len(story) <= 1600:
            raise ValueError('请填写角色名、固定外观（1–300 字）和故事（1–1600 字）')
        if count not in range(1,5) or reference.shape[0] != 1 or (profile is not None and profile.shape[0] != 1):
            raise ValueError('请选择 1–4 场，每个图片输入只接一张图')
        request = dict(role=role, story=story, count=count)
        result, hit = plan_shots(request)
        scenes, script, review = format_shots(result['shots'])
        subject = role + '。同一位成年角色，写实电影，自然原声，无旁白、对白、配乐和字幕。'
        description = role + '. Natural cinematic light, realistic colors.'
        data = CharacterBoard().create(reference, name, description, scenes, seed, reuse,
                                       prompt=cls.hidden.prompt, extra_pnginfo=cls.hidden.extra_pnginfo, profile=profile)
        board, = data['result']
        folder = output() / board['meta']['folder']
        record = dict(request=request, result=result, reused=hit, description=description,
                      scenes=scenes, subject=subject, script=script, seed=seed)
        save(folder/'direction.json', record)
        review = f"分镜编号  {folder.name}\n{count} 场 · {count*3} 镜 · {count*15} 秒\n\n" + review
        (folder/'shots.txt').write_text(review)
        return io.NodeOutput(board, subject, script, review, ui=data['ui'])
