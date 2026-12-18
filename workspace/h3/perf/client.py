"""E1 client. Send identical local FL2VA requests without hitting ComfyUI caches."""
import hashlib
from contextlib import nullcontext
import json
import re
import time
from pathlib import Path
import trace_capture

ROOT = Path(__file__).resolve().parents[3]


def fixtures():
    baseline = json.loads((ROOT/'workspace/comfy/18-api.json').read_text())['prompt']['3']['inputs']
    bowl = ROOT/'workspace/comfy/input/h3-first.png'
    output = ROOT/'outputs/h3/comfyui'
    shots = json.loads((output/'20261215T170004Z-ebbe9386/shots.json').read_text())['shots']
    rows = [('warm1', bowl, baseline['prompt'], 1210), ('warm2', bowl, baseline['prompt'], 1211),
            ('bowl', bowl, baseline['prompt'], baseline['seed'])]
    for name, i in [('aerial', 3), ('keeper', 5)]:
        spec = shots[i-1]['spec']
        src = output/f'storyboards/minute-bf6d53f357dc/frame-{i:02d}.png'
        rows.append((name, src, spec['prompt'], spec['seed']))
    return [(name, str(src.relative_to(ROOT)), src.read_bytes(), prompt, seed)
            for name, src, prompt, seed in rows]


def trace_inputs(first_frame=None):
    """Prepare the workflow-18 pair without any storyboard prerequisites."""
    from io import BytesIO
    from PIL import Image

    path = first_frame or ROOT/'workspace/comfy/input/h3-first.png'
    if not path.is_absolute() or not path.is_file():
        raise ValueError('expected an absolute path to a local PNG file')
    image = path.read_bytes()
    with Image.open(BytesIO(image), formats=['PNG']) as frame:
        if frame.size != (1344,768) or frame.is_animated:
            raise ValueError('expected a 1344 x 768 still PNG for workflow 18')
        frame.load()
    baseline = json.loads((ROOT/'workspace/comfy/18-api.json').read_text())['prompt']['3']['inputs']
    seed = baseline['seed']
    return [(name,'inputs/first-frame.png',image,baseline['prompt'],value)
            for name,value in [('warm1',seed+1),('bowl',seed)]]


def replay(path):
    """Load only image bytes, prompts and seeds. Never execute archived commands."""
    plan = json.loads((path/'plan.json').read_text())
    if plan.get('diagnose') or plan.get('trace') or plan.get('control'):
        raise ValueError('select a complete timing run')
    base = path/plan['variants'][0]
    rows = []
    for name in ('warm1','warm2','bowl','aerial','keeper'):
        item = json.loads((base/name/'request.json').read_text())
        image = (path/'inputs'/Path(item['image']).name).read_bytes()
        if hashlib.sha256(image).hexdigest() != item['sha256']:
            raise ValueError('input changed: '+name)
        rows.append((name,item['image'],image,item['fields']['prompt'],int(item['fields']['seed'])))
    return rows


def save(path, data):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


def checked(response):
    if not response.ok:
        raise RuntimeError(f'HTTP {response.status_code} {response.text[:600]}')
    return response


def fetch(session, base, fields, image):
    url = base+'/videos'
    t0 = time.monotonic()
    start = time.time()
    job = checked(session.post(url, data=fields, files={'input_reference': (
        'first_frame.png', image, 'image/png')}, timeout=90)).json()
    submitted = time.monotonic()
    job_id = job['id']
    if not re.fullmatch('[a-zA-Z0-9_-]+', job_id):
        raise ValueError('invalid job id')
    url += '/'+job_id
    while job['status'] != 'completed':
        if job['status'] in ('failed','cancelled','canceled','error'):
            raise RuntimeError(str(job)[:1000])
        if time.monotonic() - t0 > 900:
            raise TimeoutError(job_id)
        time.sleep(0.2)
        job = checked(session.get(url, timeout=60)).json()
    completed = time.monotonic()
    video = checked(session.get(url+'/content', timeout=60)).content
    elapsed = time.monotonic() - t0
    end = time.time()
    if video[4:8] != b'ftyp':
        raise ValueError('invalid MP4')
    try:
        checked(session.delete(url, timeout=10))
    except Exception as e:
        print('Job cleanup failed', type(e).__name__, flush=True)
    return job, video, dict(start_epoch=start, end_epoch=end, api_s=round(elapsed, 4),
                             submit_s=round(submitted-t0, 4), completed_s=round(completed-t0, 4))


def timings(log, offset):
    with log.open('rb') as stream:
        stream.seek(offset)
        chunk = stream.read().decode(errors='replace')
    stats = {}
    for field, pattern, scale in [
        ('engine_s', r'\[OmniTiming\].*?engine=([\d.]+)s', 1),
        ('encode_s', r'Video response encoding .*?:\s*([\d.]+) ms', 0.001),
    ]:
        values = re.findall(pattern, chunk)
        if values:
            stats[field] = round(float(values[-1])*scale, 6)
    return stats


def measure(folder, session, base, meta, inputs):
    data = list(inputs)
    if meta.get('trace'):
        data = [r for r in data if r[0] in ('warm1','bowl')]
        if [r[0] for r in data] != ['warm1','bowl']:
            raise ValueError('trace requires one warm1 then one bowl request')
        trace_capture.check_guard(session,base)
    elif meta['diagnose']:
        data = [data[0],data[2]]
    elif meta['variant'] in ('B-default', 'A-LOC'):
        data[2:] = reversed(data[2:])
    log = folder/'server.log'
    for idx, (name, path, image, prompt, seed) in enumerate(data):
        if (folder.parent/'STOP').exists():
            return
        dest = folder/name
        dest.mkdir()
        fields = dict(model=meta['cmd'][5], prompt=prompt, width='1344', height='768',
                      num_frames='120', fps='24', n='1', num_inference_steps='4',
                      guidance_scale='1.0', true_cfg_scale='1.0', seed=str(seed),
                      vae_use_slicing='False', vae_use_tiling='False', flow_shift='6.0',
                      lora=json.dumps(dict(name='FrameTurbo4',
                          local_path=meta['cmd'][meta['cmd'].index('--lora-path')+1],scale=1.0)),
                      extra_params=json.dumps(dict(task='fl2va',frame_indices=[0],
                                                   audio_flow_shift=3.0,latent_upscale=False)),
                      return_stage_metrics='true')
        if meta.get('e9'):
            spec = meta['e9'][idx]
            if name != spec['name'] or name.startswith('warm') != spec['warmup']:
                raise ValueError('unexpected E9 request order')
            fields.update({k:str(spec[k]) for k in ('width','height','num_frames')})
        save(dest/'request.json',dict(fields=fields,image=path,sha256=hashlib.sha256(image).hexdigest()))
        offset = log.stat().st_size
        capture = meta.get('trace') and name == 'bowl'
        with trace_capture.profile(session,base,folder) if capture else nullcontext():
            job, video, stats = fetch(session,base,fields,image)
        (dest/'h3.mp4').write_bytes(video)
        save(dest/'job.json',job)
        stats.update(timings(log,offset))
        stats.update(variant=meta['variant'], shot=name, seq=idx+1, warmup=name.startswith('warm'), seed=seed,
                     sha256=hashlib.sha256(video).hexdigest(), job=job['id'])
        save(dest/'timing.json',stats)
        print(time.strftime('%H%M%S',time.gmtime()),meta['variant'],name,stats.get('engine_s'),stats['api_s'],flush=True)
