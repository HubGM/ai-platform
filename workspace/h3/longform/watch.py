"""Back off our test process if another CUDA user arrives while H3 loads."""
import csv,json,os,sys,time,signal,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'tmp/comfy'))
from check import call
ui=int(sys.argv[1]);cards=sys.argv[2].split(',');ids=sys.argv[3:]
def query(which,fields):
    lines=subprocess.check_output(['nvidia-smi','--query-'+which+'='+fields,'--format=csv,noheader,nounits'],text=True)
    return list(csv.reader(lines.splitlines(),skipinitialspace=True))
uuids={u for k,u in query('gpu','index,uuid') if k in cards}
assert len(uuids)==len(cards) and len(cards) in (2,4)
def collision():
    for u,p in query('compute-apps','gpu_uuid,pid'):
        if u not in uuids or not p.isdigit():continue
        try:
            if (Path('/proc')/p).stat().st_uid!=os.getuid():return True
        except FileNotFoundError:continue
    return False
def stop_test():
    mine=set()
    for i in ids:
        f=root/f'logs/comfy/accept-h3/{i}.submit.json'
        if f.is_file():mine.add(json.loads(f.read_text())['prompt_id'])
    jobs=call('/api/queue')['queue_running']
    if len(jobs)!=1 or jobs[0][1] not in mine:return False
    parent=Path('/proc')/str(ui)
    if not parent.exists() or parent.stat().st_uid!=os.getuid():return False
    if b'main.py' not in (parent/'cmdline').read_bytes().split(b'\0'):return False
    for p in subprocess.check_output(['ps','--ppid',str(ui),'-o','pid='],text=True).split():
        child=Path('/proc')/p
        if not child.exists() or child.stat().st_uid!=os.getuid():continue
        args=(child/'cmdline').read_bytes().split(b'\0')
        if b'--lora-path' not in args or b'8091' not in args:continue
        if not any(str(root/'models/MiniMax-H3'/m).encode() in args for m in ['FL2VA','Ref2VA']):continue
        print('Stopping our H3 test backend because a different owner joined:',p,flush=True)
        os.kill(int(p),signal.SIGINT);return True
    return False
while True:
    time.sleep(5)
    if collision() and stop_test():break
