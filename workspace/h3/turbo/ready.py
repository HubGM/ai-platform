"""Pin the Diffusers layout used by the lab's eight-step FL2VA templates."""
from pathlib import Path
import sys,json,hashlib
root=Path(__file__).resolve().parents[3]
adapter=root/'models/LightX2V-H3-Turbo/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors'
sha='4c94278f9207209c193efd489e89c992d225e3fb3986c3658cf992c1e51f7b39'
def check():
    log=root/'logs/h3/accel'
    state=json.loads((log/'sync.json').read_text())
    if state.get('state')!='complete' or state.get('revision')!='ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e':
        raise RuntimeError('Turbo 8 步尚未就绪，请检查 logs/h3/accel/sync.json')
    if adapter.resolve()!=adapter or adapter.stat().st_dev!=root.stat().st_dev or root.stat().st_dev==Path('/').stat().st_dev:
        raise RuntimeError('适配器需要位于项目数据盘')
    rec=next(v for v in json.loads((log/'verified.json').read_text()) if v['file']==adapter.name)
    if rec['sha256']!=sha or adapter.stat().st_size!=1543291302 or adapter.stat().st_mtime_ns!=rec['mtime_ns']:
        raise RuntimeError('适配器文件已变化')
    if '--full' in sys.argv:
        with adapter.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=sha:raise RuntimeError('Turbo 哈希不匹配')
    return adapter
if __name__=='__main__':print(check())
