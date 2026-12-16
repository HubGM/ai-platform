from pathlib import Path
import sys,json,hashlib
root=Path(__file__).resolve().parents[3]
base=root/'models/LightX2V-H3-Turbo'
log=root/'logs/h3/turbo2'
revision='ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e'
adapters={
'RefTurbo8':('minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors','9bac880b1a5d7ac052171cf6cce769f0cceaaa42ffa51de4b8e41143a2bdd2d2'),
'RefTurbo4':('minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors','9e642fc8749c74f8da5e2382877ab5c7aa37b9a73b7fd0d6d457bd1b3cb1ae99'),
'FrameTurbo4':('minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors','c3d4a2cf618efea71b9e21a4baaa12d412f1eb6c2b6f86efacaf0ebb6814b689')}
def check(key,full=False):
    name,sha=adapters[key]
    path=base/name
    rec=json.loads((log/(key+'.verified.json')).read_text())
    st=path.stat()
    if not (path.resolve()==path and st.st_dev==root.stat().st_dev!=Path('/').stat().st_dev and rec['revision']==revision and rec['file']==name and rec['sha256']==sha and rec['mtime_ns']==st.st_mtime_ns and rec['bytes']==st.st_size):
        raise RuntimeError('适配器校验记录不匹配')
    if full:
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=sha:raise RuntimeError('适配器校验失败')
    return path
if __name__=='__main__':print(check(sys.argv[1],'--full' in sys.argv))
