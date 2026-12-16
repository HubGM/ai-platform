import os,re,signal,time
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"turbo2"))
from ready import *
log=root/"logs/h3/longform"
sys.path.insert(0,str(root/'tmp/comfy'))
from check import call
i=sys.argv[1]
events=(log/f'{i}.events').read_text()
pids=set(re.findall(r'APIServer pid=(\d+)\).*OmniTiming',events))
pid,=pids
proc=Path('/proc')/pid
if not proc.exists():sys.exit(0)
assert proc.stat().st_uid==os.getuid() and (proc/'comm').read_text().strip()=='vllm'
args=(proc/'cmdline').read_bytes().split(b'\0')
assert b'8091' in args and b'--lora-path' in args
f=Path(os.fsdecode(args[args.index(b'--lora-path')+1]))
assert f.parent==base and f.name in [v[0] for v in adapters.values()]+['minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors']
assert any(str(root/'models/MiniMax-H3'/m).encode() in args for m in ['FL2VA','Ref2VA'])
ppid=next(x.split()[1] for x in (proc/'status').read_text().splitlines() if x.startswith('PPid:'))
parent=(Path('/proc')/ppid/'cmdline').read_bytes().split(b'\0')
assert parent[0]==str(root/'envs/comfyui/bin/python').encode() and b'main.py' in parent
job=json.loads((root/f'logs/comfy/accept-h3/{i}.acceptance.json').read_text())
assert call('/api/jobs/'+job['prompt_id'])['status']=='completed'
with (root/'logs/comfy/h3.log').open('rb') as fh:
    fh.seek(int((log/f'{i}.offset').read_text()))
    data=fh.read()
assert data.count(b'Video sampling params:')==3 and data.count(b"OmniTiming")==3
assert not any(call('/api/queue').values())
os.kill(int(pid),signal.SIGINT)
for retry in range(70):
    if not proc.exists() or (proc/'stat').read_text().split()[2]=='Z':break
    time.sleep(1)
print('Stopped idle test server',pid,f.name)
