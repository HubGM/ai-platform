"""Install the matching Ref2VA partition without mutating FL2VA or its manifest."""
import os,json,shutil,fcntl,signal,time,urllib.request,sys
from pathlib import Path
import download_ranges as r
os.umask(0o077)
log=r.ROOT/'logs/setup/ref2va'
r.STATE=log/'status.json'
lock=(r.ROOT/'locks/ref2va-sync.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
target=r.DEST/'Ref2VA'
assert target.resolve()==target and target.stat().st_dev!=Path('/').stat().st_dev
meta=json.loads((log/'hf.json').read_text())
fl=json.loads(r.MANIFEST.read_text())
assert fl['revision']==meta['sha']=='12253298adb81e36757eabebb81d2ba1c0cc70cc'
def digest(x): return x.get('lfs',{}).get('sha256') or x['blobId']
old={(digest(x),x['size']):x['rfilename'] for x in fl['files'] if x['rfilename'].startswith('FL2VA/')}
entries=[x for x in meta['siblings'] if x['rfilename'].startswith('Ref2VA/')]
assert len(entries)==81
ms={f['Path']:f for f in json.loads((log/'ms.json').read_text())['Data']['Files']}
for x in entries:
    filename=x['rfilename']
    assert (r.DEST/filename).resolve().is_relative_to(target)
    assert ms[filename]['Size']==x['size'] and ('lfs' not in x or ms[filename]['Sha256']==digest(x))
    x['local']=old.get((digest(x),x['size']))
entries.sort(key=lambda x:(not x['local'],x['rfilename']))
manifest=dict(repo_id=fl['repo_id'],revision=fl['revision'],files=entries)
r.atomic_json(log/'manifest.json',manifest)
total=sum(x['size'] for x in entries)
remote=sum(x['size'] for x in entries if not x['local'])
print('total, remote',total,remote,flush=True)
if '--plan' in sys.argv: sys.exit()
assert all(json.loads((r.ROOT/f'logs/comfy/accept-h3/{j}.acceptance.json').read_text())['status']=='success' for j in ('02','03'))
assert shutil.disk_usage(target).free>total+30*2**30
signal.signal(signal.SIGTERM, lambda *_: r.STOP.set())
signal.signal(signal.SIGINT, lambda *_: r.STOP.set())
r.SOURCE='modelscope' if '--hf' not in sys.argv else 'huggingface'
r.DIRECT=r.SOURCE=='modelscope'
if r.DIRECT:r.OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))
verified=[]
size=0
started=time.time()
def state(s,**kw):
    r.atomic_json(r.STATE,dict(state=s,updated_epoch=time.time(),revision=meta['sha'],expected_bytes=total,verified_bytes=size,verified_files=len(verified),source=r.SOURCE,**kw))
for e in entries:
    if r.STOP.is_set():sys.exit(130)
    path=r.DEST/e['rfilename']
    path.parent.mkdir(parents=True,exist_ok=True)
    state('verifying' if path.exists() else 'copying' if e['local'] else 'downloading',file=e['rfilename'])
    result=r.hashes(path,e)
    if result is None and path.exists():raise ValueError('Invalid existing file: '+str(path))
    if not result and e['local']:
        temp=path.with_name(path.name+'.localcopy')
        shutil.copyfile(r.DEST/e['local'],temp)
        result=r.hashes(temp,e)
        if not result:raise ValueError('Local hash mismatch '+str(path))
        temp.replace(path)
    if not result:
        for retry in range(6):
            try:
                result=r.transfer(manifest,e,12,32*2**20,size,total)
                break
            except RuntimeError as exc:
                if r.STOP.is_set():sys.exit(130)
                state('network_retry',file=e['rfilename'],error=r.safe_error(exc))
                if retry==5:raise
                r.STOP.wait(40)
    verified.append(dict(**result,local=e['local'],mtime_ns=path.stat().st_mtime_ns))
    size+=e['size']
    r.atomic_json(log/'verified.json',verified)
assert size==total and all(x['hash_verified'] for x in verified)
state('complete',all_hashes_verified=True,seconds=time.time()-started)
print('Verified',size,len(verified))
