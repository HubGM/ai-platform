"""Ensure only a complete, verified, unchanged Ref2VA snapshot gets launched."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]
log=root/'logs/setup/ref2va'
def check():
    status=json.loads((log/'status.json').read_text())
    if status.get('state')!='complete' or not status.get('all_hashes_verified'):
        raise RuntimeError('Ref2VA 权重尚未完成同步和校验')
    manifest=json.loads((log/'manifest.json').read_text())
    verified=json.loads((log/'verified.json').read_text())
    if status['revision']!=manifest['revision'] or len(verified)!=len(manifest['files']) or len(verified)!=81:
        raise RuntimeError('Ref2VA 版本或文件数量有误')
    for file,entry in zip(verified,manifest['files']):
        path=root/'models/MiniMax-H3'/entry['rfilename']
        stat=path.stat()
        if not (file['file']==entry['rfilename'] and file['hash_verified'] and stat.st_size==entry['size']
                and stat.st_mtime_ns==file['mtime_ns'] and stat.st_dev==root.stat().st_dev):
            raise RuntimeError('Ref2VA 文件已更改，请重新校验 '+str(path))
if __name__=='__main__': check()
