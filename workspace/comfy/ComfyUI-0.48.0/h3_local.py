"""Local-only bridge for this user's ComfyUI. No credentials in workflows."""
import asyncio
import runpy
import atexit
import base64
import functools
import logging
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import threading
import time
import urllib.request
import json
from aiohttp import web

ROOT = Path(__file__).resolve().parents[3]
BASE = "http://127.0.0.1:8091/v1"
MODEL = str(ROOT / "models/MiniMax-H3/FL2VA")
REF_MODEL = str(ROOT / "models/MiniMax-H3/Ref2VA")
FAST_MODEL = "FastH3"
TURBO_FILE = str(ROOT/'models/LightX2V-H3-Turbo/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors')
def turbo_lora():
    return dict(name='h3-turbo-8-v12',local_path=TURBO_FILE,scale=1.0)
TURBO2_CHECK = ROOT/'workspace/h3/turbo2/ready.py'
TURBO2 = runpy.run_path(str(TURBO2_CHECK))['adapters']
def turbo2_lora(key):
    path=ROOT/'models/LightX2V-H3-Turbo'/TURBO2[key][0]
    return dict(name=key,local_path=str(path),scale=1.0)
loaded = None
PASSWORD = (ROOT / "workspace/comfy/private/password").read_text().strip()
if len(PASSWORD) < 20:
    raise RuntimeError("Missing ComfyUI password")
AUTH = "Basic " + base64.b64encode(("chyan:" + PASSWORD).encode()).decode()
KEY = secrets.token_hex(32)
IDLE_SECONDS = 600
LOG = ROOT / "logs/comfy/h3.log"
guard = threading.RLock()
child = None
active = 0
last_used = 0.0

@web.middleware
async def personal_access(request, handler):
    if not secrets.compare_digest(request.headers.get("Authorization","").encode(), AUTH.encode()):
        return web.Response(status=401, headers={"WWW-Authenticate": 'Basic realm="Personal ComfyUI"'})
    return await handler(request)

def auth_headers(url):
    if url.rstrip("/") != BASE:
        raise ValueError("此工作流只连接本机 H3，请使用 " + BASE)
    return {"Authorization": "Bearer " + KEY}

def _stop():
    global child
    with guard:
        if child is not None and child.poll() is None:
            logging.info("Releasing the ComfyUI H3 backend, PID %d", child.pid)
            child.send_signal(signal.SIGINT)
            try:
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                child.terminate()
                child.wait(timeout=30)
        child = None

def _watch():
    while True:
        time.sleep(10)
        with guard:
            if child is not None and not active and time.monotonic() - last_used >= IDLE_SECONDS:
                _stop()

def _start(model, turbo=False, profile=None):
    global child, loaded
    backend=profile or ('Turbo8' if turbo else Path(model).name)
    if profile:
        result=subprocess.run([ROOT/'envs/comfyui/bin/python','-B',TURBO2_CHECK,profile],capture_output=True,text=True)
        if result.returncode:raise RuntimeError('适配器未就绪，请检查 logs/h3/turbo2 下的校验记录。')
    if turbo:
        result=subprocess.run([ROOT/'envs/comfyui/bin/python','-B',ROOT/'workspace/h3/turbo/ready.py'],capture_output=True,text=True)
        if result.returncode:raise RuntimeError('Turbo 权重未就绪。'+result.stderr[-220:])
    if model == FAST_MODEL:
        result = subprocess.run([ROOT/'envs/comfyui/bin/python','-B',ROOT/'workspace/h3/fast/ready.py'],
                                capture_output=True,text=True)
        if result.returncode:
            raise RuntimeError('FastH3 未就绪。' + result.stderr[-240:])
    if model == REF_MODEL:
        result = subprocess.run([ROOT/'envs/comfyui/bin/python','-B',ROOT/'workspace/h3/ref2va_ready.py'],
                                capture_output=True,text=True)
        if result.returncode:
            raise RuntimeError('Ref2VA 未就绪。查看 logs/setup/ref2va/status.json。' + result.stderr[-220:])
    with guard:
        if child is not None and loaded != backend:
            _stop()
        if child is None or child.poll() is not None:
            with socket.socket() as sock:
                if sock.connect_ex(("127.0.0.1",8091)) == 0:
                    raise RuntimeError("端口 8091 已被占用。未连接或关闭其他服务。")
            env = os.environ.copy()
            for name in ("AI_PLATFORM_ROOT","CUDA_VISIBLE_DEVICES","PYTHONPATH","VIRTUAL_ENV",
                         "OMP_NUM_THREADS","CUDA_HOME","LD_LIBRARY_PATH","TORCH_HOME"):
                env.pop(name,None)
            env.update(H3_PARTITION=backend, CUDA_DEVICE_ORDER="PCI_BUS_ID", H3_NCCL_PROFILE="default",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                       VLLM_API_KEY=KEY, VLLM_OMNI_SERVER_STORAGE__PATH=str(ROOT/"tmp/comfy/omni"))
            with LOG.open("a") as log:
                print(time.strftime("%F %T"),"H3 startup",backend,env.get("H3_GPU_GROUP","numa1"),file=log,flush=True)
                child = subprocess.Popen([ROOT/"workspace/h3/serve_fl2va_4gpu.sh","--run"],
                    stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                    env=env,cwd=ROOT,start_new_session=True)
            loaded=backend
        proc=child
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    # Cold loads on the shared disk can exceed 12 minutes. The worker
    # process is checked on each poll so a failed start still exits promptly.
    startup_deadline = time.monotonic() + 2400
    while time.monotonic() < startup_deadline:
        if proc.poll() is not None:
            raise RuntimeError("H3 未能启动，请检查 GPU 占用和预检日志 " + str(LOG))
        try:
            req=urllib.request.Request(BASE+"/models",headers=auth_headers(BASE))
            with op.open(req,timeout=3) as r:
                models=json.load(r)["data"]
            if not any(m["id"]==model for m in models):
                raise RuntimeError(f"Unexpected H3 model list: {models}")
            logging.info("H3 %s is ready", Path(model).name)
            return
        except OSError:
            time.sleep(2)
    _stop()
    raise TimeoutError("H3 startup timeout. See "+str(LOG))

def managed(func):
    @functools.wraps(func)
    async def generate(self,*args,**kwargs):
        global active,last_used
        auth_headers(self.base_url)
        model = kwargs.get("model")
        adapter=kwargs.get("lora") or {}
        turbo=adapter.get('local_path')==TURBO_FILE
        if turbo and (model!=MODEL or adapter.get('scale')!=1.0 or (kwargs.get('sampling_params') or {}).get('num_inference_steps')!=8):
            raise ValueError('Turbo v1.2 需要 FL2VA、8 步以及权重系数 1')
        profile=next((k for k in TURBO2 if adapter.get('local_path')==turbo2_lora(k)['local_path']),None)
        if profile:
            expected=REF_MODEL if profile.startswith('Ref') else MODEL
            if model!=expected or adapter.get('scale')!=1.0 or (kwargs.get('sampling_params') or {}).get('num_inference_steps')!=int(profile[-1]):
                raise ValueError('Turbo 模型分区、权重或采样步数不匹配')
        needs_ref = kwargs.get("references") is not None
        if kwargs.get('spec_model') == 'MiniMax-H3' and model != FAST_MODEL:
            raise ValueError("FastH3 部署节点请保持 FastH3 和 Preview，原生模型请使用原模板")
        if model == FAST_MODEL:
            if (kwargs.get('sampling_params') or {}).get('num_inference_steps') != 4 or kwargs.get('fps') != 24:
                raise ValueError("FastH3 Preview 仅支持 4 步、24 fps，请使用 11 模板")
            if any(kwargs.get(field) is not None for field in ('references','frame','first_frame','last_frame','lora','latent_edit','timeline_guides')):
                raise ValueError("FastH3 Preview 仅支持纯文本输入，不接受图像或额外权重")
        elif model != (REF_MODEL if needs_ref else MODEL):
            raise ValueError("参考素材请用 04 Ref2VA，文生和首尾帧请用 01 到 03 FL2VA")
        with guard:
            if active:
                raise RuntimeError("H3 正在处理另一条任务，请稍后重试")
            active+=1
        try:
            await asyncio.to_thread(_start, model, turbo, profile)
            return await func(self,*args,**kwargs)
        finally:
            with guard:
                active-=1
                last_used=time.monotonic()
    return generate

atexit.register(_stop)
threading.Thread(target=_watch,daemon=True,name="h3-idle").start()
