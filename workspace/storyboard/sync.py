"""Fetch the pinned Diffusers layout, reusing our resumable range transfer."""
import sys,os,fcntl,signal,json,time,shutil,urllib.request,urllib.parse
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'workspace/h3'))
import download_ranges as r
os.umask(0o077)
logs=root/'logs/storyboard'
lock=(root/'locks/klein-sync.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
r.DEST=root/'models/FLUX.2-klein-4B'
r.DEST.mkdir(exist_ok=True)
assert r.DEST.stat().st_dev==root.stat().st_dev!=Path('/').stat().st_dev
r.STATE=logs/'status.json'
h=json.loads((logs/'k-hf.json').read_text())
ms={x['Path']:x for x in json.loads((logs/'k-ms.json').read_text())['Data']['Files']}
assert h['id']=='black-forest-labs/FLUX.2-klein-4B' and h['sha']=='e7b7dc27f91deacad38e78976d1f2b499d76a294'
files=[x for x in h['siblings'] if x['rfilename'].startswith(('text_encoder/','tokenizer/','transformer/','scheduler/','vae/')) or x['rfilename'] in ('model_index.json','LICENSE.md','README.md')]
files.sort(key=lambda x:x['size'])
for x in files:
    name=x['rfilename']
    assert (r.DEST/name).resolve().is_relative_to(r.DEST) and name in ms
    x['same_size']=ms[name]['Size']==x['size']
    if 'lfs' in x:assert x['same_size'] and ms[name]['Sha256']==x['lfs']['sha256']
manifest={'repo_id':h['id'],'revision':h['sha'],'files':files}
r.atomic_json(logs/'manifest.json',manifest)
r.OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))
r.SOURCE='modelscope'
r.DIRECT=True
orig=r.public_url
def url(manifest,entry,start,end):
    return orig(manifest,entry,start,end).replace('MiniMax/MiniMax-H3/',manifest['repo_id']+'/')
r.public_url=url
for sig in (signal.SIGTERM,signal.SIGINT): signal.signal(sig,lambda *_:r.STOP.set())
total=sum(x['size'] for x in files)
assert shutil.disk_usage(r.DEST).free>total+30*2**30
print('files',len(files),'total',total,'GiB',total/2**30)
verified=[]
used=0
def state(s,**kw):
    r.atomic_json(r.STATE,dict(state=s,updated_epoch=time.time(),revision=h['sha'],expected_bytes=total,verified_bytes=used,verified_files=len(verified),**kw))
for x in files:
    name=x['rfilename']
    path=r.DEST/name
    path.parent.mkdir(parents=True,exist_ok=True)
    state('checking',file=name)
    result=r.hashes(path,x)
    if not result and x['size']<2**20:
        for attempt in range(12):
            if r.STOP.is_set():sys.exit(130)
            try:
                temporary=path.with_name(path.name+'.fetch')
                hf=attempt%2==1 or not x['same_size']
                opener=urllib.request.build_opener() if hf else r.OPENER
                u=('https://huggingface.co/'+h['id']+'/resolve/'+h['sha']+'/' if hf else 'https://modelscope.cn/models/'+h['id']+'/resolve/master/')+name
                with opener.open(u,timeout=35) as fd:temporary.write_bytes(fd.read(x['size']+1))
                result=r.hashes(temporary,x)
                if result:
                    temporary.replace(path)
                    break
            except Exception as exc: print(name,r.safe_error(exc))
            r.STOP.wait(2)
        assert result,name
    if not result:
        for attempt in range(10):
            if r.STOP.is_set():sys.exit(130)
            try:
                result=r.transfer(manifest,x,8,16*2**20,used,total)
                break
            except RuntimeError as exc:
                state('retry',error=r.safe_error(exc),file=name)
                r.STOP.wait(30)
    assert result and result['hash_verified']
    verified.append(dict(**result,mtime_ns=path.stat().st_mtime_ns))
    used+=x['size']
    r.atomic_json(logs/'verified.json',verified)
    print('verified',name,used)
assert used==total
state('complete',all_hashes_verified=True)
