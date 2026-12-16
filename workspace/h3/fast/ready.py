"""Verify the fixed data-disk adapter before any four-card launch."""
import json,hashlib,sys
from pathlib import Path
root=Path(__file__).resolve().parents[3]
logs=root/'logs/h3/fast'
name='FastVideo-FastH3-4-step-Preview-v1-LoRA'
file=root/'models'/name/'dense-datafree/adapter_model.safetensors'
sha='4ce198c83132251b7fd0de2503823aa49c53983f068318f66cb19eaefb7fcc12'
def ready():
    record=json.loads((logs/'sync.json').read_text())
    if record.get('state')!='complete' or record.get('revision')!='f509e629374cac104e7f62daecce6d1488a3041d':
        raise RuntimeError('FastH3 适配器尚未完成校验，详见 logs/h3/fast/sync.json')
    if file.resolve()!=file or file.stat().st_dev!=root.stat().st_dev or file.stat().st_dev==Path('/').stat().st_dev or file.stat().st_size!=1485626152:
        raise RuntimeError('FastH3 适配器路径或文件大小异常')
    entry=next(x for x in json.loads((logs/'verified.json').read_text()) if x['file']=='dense-datafree/adapter_model.safetensors')
    if not entry['sha256_verified'] or entry['sha256']!=sha or file.stat().st_mtime_ns!=entry['mtime_ns']:
        raise RuntimeError('FastH3 适配器有变化，请重新校验')
    if '--full' in sys.argv:
        with file.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=sha:raise RuntimeError('FastH3 SHA-256 不匹配')
            f.seek(0)
            n=int.from_bytes(f.read(8),'little')
            meta=json.loads(f.read(n))['__metadata__']
            if 'fasth3' not in meta['finetuned_model'].lower():raise RuntimeError('未识别出 FastH3')
    return file
if __name__=='__main__':print(ready())
