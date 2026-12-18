"""Independent, time-bounded PyTorch trace of one hot H3 request.

Only this standard-library module is copied to the server's private middleware
directory. A separate ASGI check covers the profiler routes outside /v1.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import mmap
import os
import re
import secrets
import shutil
import time


class TraceGuard:
    def __init__(self, app):
        self.app = app
        key = os.environ.get('VLLM_API_KEY')
        if not key:
            raise RuntimeError('missing private capture key')
        self.expected = b'Bearer ' + key.encode('ascii')

    async def __call__(self, scope, receive, send):
        if scope['type'] in ('http', 'websocket'):
            auth = dict(scope.get('headers', ())).get(b'authorization', b'')
            if not secrets.compare_digest(self.expected, auth):
                if scope['type'] == 'websocket':
                    await send({'type':'websocket.close', 'code':1008})
                else:
                    await send({'type':'http.response.start', 'status':401, 'headers':[]})
                    await send({'type':'http.response.body', 'body':b''})
                return
        await self.app(scope, receive, send)


def configure(folder, cmd, env):
    for key in tuple(env):
        if key.startswith(('KINETO_', 'CUPTI_', 'VLLM_TORCH_PROFILER', 'TORCH_PROFILER_',
                           'NSYS_', 'NVIDIA_TF32_OVERRIDE', 'TORCH_LOGS', 'TORCH_TRACE',
                           'VLLM_PROFILER_', 'CUDA_INJECTION', 'TORCH_COMPILE_DISABLE',
                           'TORCHDYNAMO_DISABLE', 'CUDA_LAUNCH_BLOCKING')):
            del env[key]
    guard = folder/'middleware'
    guard.mkdir(mode=0o700)
    shutil.copyfile(__file__, guard/'h3_trace_guard.py')
    env['PYTHONPATH'] = str(guard)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    traces = folder/'traces'
    traces.mkdir(mode=0o700)
    config = dict(profiler='torch', torch_profiler_dir=str(traces),
                  torch_profiler_with_stack=False, torch_profiler_use_gzip=False,
                  torch_profiler_dump_cuda_time_total=False, torch_profiler_with_memory=False,
                  torch_profiler_record_shapes=False, ignore_frontend=True)
    cmd.extend(['--middleware', 'h3_trace_guard.TraceGuard', '--profiler-config', json.dumps(config)])


def check_guard(session, base):
    url = base.removesuffix('/v1') + '/start_profile'
    reply = session.get(url, headers={'Authorization':None}, timeout=10, allow_redirects=False)
    if reply.status_code != 401:
        raise RuntimeError('profiler routes need a private local bearer token')


def control(session, base, start):
    body = {'stages':[0]}
    if start:
        body['profile_prefix'] = 'h3hot'
    url = base.removesuffix('/v1') + ('/start_profile' if start else '/stop_profile')
    response = session.post(url, json=body, timeout=(5,600), allow_redirects=False)
    if response.status_code != 200 or response.json().get('status') != 'SUCCESS':
        raise RuntimeError(f'profiler control failed ({response.status_code}), check server.log')


@contextmanager
def profile(session, base, folder):
    """The first warmup is complete before entering this block."""
    evidence = {'shot':'bowl', 'start_requested':time.time()}
    try:
        control(session, base, True)
        evidence['started'] = time.time()
        yield
    finally:
        evidence['stop_requested'] = time.time()
        try:
            control(session, base, False)
            evidence['stopped'] = time.time()
        finally:
            (folder/'trace_control.json').write_text(json.dumps(evidence, indent=2))


def verify(folder):
    """Fail if a rank is missing, duplicated or captured CPU events only.

    Stream verification without loading all CPU events into RAM. The offline
    analysis separately parses the actual event intervals for each device.
    """
    ranks = json.loads((folder/'rank.json').read_text())['workers']
    entries = []
    for worker in ranks:
        rank = worker['rank']
        hits = list((folder/'traces').rglob(f'trace_rank{rank}.json'))
        if len(hits)!=1 or not hits[0].stat().st_size:
            raise ValueError(f'expected one nonempty trace for rank {rank}')
        path = hits[0]
        with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if not re.search(rb'"cat"\s*:\s*"kernel"', data):
                raise ValueError(f'no CUDA kernel events in rank {rank}, check CUPTI')
            entries.append(dict(rank=rank, gpu=worker['index'], file=str(path.relative_to(folder)),
                                size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
    if sorted(d['rank'] for d in entries) != list(range(4)):
        raise ValueError('expected four distinct ranks')
    capture = json.loads((folder/'trace_control.json').read_text())
    timing = json.loads((folder/'bowl/timing.json').read_text())
    warm = json.loads((folder/'warm1/timing.json').read_text())
    if not (warm['end_epoch'] <= capture['start_requested'] <= capture['started'] <=
            timing['start_epoch'] < timing['end_epoch'] <= capture['stop_requested'] <= capture['stopped']):
        raise ValueError('invalid warmup or profiling window')
    capture.update(ok=True, job=timing['job'], traces=entries)
    (folder/'capture.json').write_text(json.dumps(capture, indent=2))
