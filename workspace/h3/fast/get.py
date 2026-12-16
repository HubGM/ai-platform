import sys,fcntl,os,urllib.request,json,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'workspace/h3'))
import download_ranges as r
os.umask(0o077)
lock=(root/'locks/fast-h3-download.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
log=root/'logs/h3/fast'
name='FastVideo-FastH3-4-step-Preview-v1-LoRA'
meta=json.loads((log/(name+'.json')).read_text())
assert meta['id']=='FastVideo/'+name and meta['sha']=='f509e629374cac104e7f62daecce6d1488a3041d'
files=[x for x in meta['siblings'] if x['rfilename'] in ('README.md','adapter_manifest.json','LICENSE','dense-datafree/adapter_model.safetensors')]
assert len(files)==4
m=dict(repo_id=meta['id'],revision=meta['sha'],files=files)
r.DEST=root/'models'/name
r.DEST.mkdir(exist_ok=True)
r.STATE=log/'sync.json'
assert r.DEST.resolve()==r.DEST and r.DEST.stat().st_dev==root.stat().st_dev!=Path('/').stat().st_dev
total=sum(x['size'] for x in files)
assert shutil.disk_usage(root).free>total+30*2**30
r.atomic_json(log/'manifest.json',m)
verified=[]
for x in files:
    f=r.DEST/x['rfilename']
    res=r.hashes(f,x)
    if res is None:
        if x['size']>100000:
            res=r.transfer(m,x,12,8*2**20,sum(s['bytes'] for s in verified),total)
        else:
            url='https://huggingface.co/'+meta['id']+'/resolve/'+meta['sha']+'/'+x['rfilename']
            for t in range(4):
                try:
                    with urllib.request.urlopen(url,timeout=25) as s:f.write_bytes(s.read(x['size']+1))
                    res=r.hashes(f,x)
                    if res:break
                except OSError as e:print(r.safe_error(e))
    assert res and res['hash_verified'],f
    print('verified',f.name)
    verified.append(dict(**res,mtime_ns=f.stat().st_mtime_ns))
r.atomic_json(log/'verified.json',verified)
r.atomic_json(r.STATE,dict(state='complete',total=total,revision=m['revision'],files=len(verified)))
