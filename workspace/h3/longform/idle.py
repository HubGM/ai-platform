from pathlib import Path
import csv,sys,subprocess,time,datetime
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'tmp/comfy'))
from check import call
def available():
    if any(call('/api/queue').values()):return set()
    if subprocess.check_output(['ss','-ltnH','sport = :8091']).strip():return set()
    def smi(mode,fields):
        return list(csv.reader(subprocess.check_output(['nvidia-smi','--query-'+mode+'='+fields,'--format=csv,noheader,nounits'],text=True).splitlines(),skipinitialspace=True))
    used={r[0] for r in smi('compute-apps','gpu_uuid,pid') if r}
    return {int(k) for k,u,m,p in smi('gpu','index,uuid,memory.used,utilization.gpu') if u not in used and int(m)<100 and int(p)<5}
last=None;ok=0
until=time.monotonic()+10800
while time.monotonic()<until:
    free=available()
    group='numa1' if free.issuperset({5,6,8,9}) else ('numa0' if free.issuperset({0,1,3,4}) else None)
    if last!=group or ok==0:print(datetime.datetime.now(datetime.timezone.utc).isoformat(),sorted(free),group,file=sys.stderr,flush=True)
    ok=ok+1 if group==last and group else (1 if group else 0)
    last=group
    if ok>=9:
        print(group)
        break
    time.sleep(25)
else:raise SystemExit('no free GPU group')
