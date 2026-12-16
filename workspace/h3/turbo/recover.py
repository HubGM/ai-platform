from pathlib import Path
import os,fcntl,json,sys,urllib.request,subprocess
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'workspace/h3'))
import download_ranges as r
log=root/'logs/h3/accel'
lock=(root/'locks/turbo-h3-download.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX)
def read(f):return json.loads(f.read_text())
m=read(log/'manifest.json')
r.DEST=root/'models/LightX2V-H3-Turbo'
x=m['files'][-1]
p=r.DEST/x['rfilename']
if not p.exists():
    ms=next(f for f in read(log/'ms.json')['Data']['Files'] if f['Path']==p.name)
    assert ms['Sha256']==x['lfs']['sha256']=='4c94278f9207209c193efd489e89c992d225e3fb3986c3658cf992c1e51f7b39'
    partial=p.with_name(p.name+'.range-part')
    state=p.with_name(p.name+'.range-state.json')
    data=read(state)
    size=x['size'];b=data['block_size']
    assert data['revision']==m['revision'] and partial.stat().st_size==size
    with partial.open('rb') as stream:
        data['completed']=[i for i,k in enumerate(range(0,size,b)) if os.lseek(stream.fileno(),k,os.SEEK_HOLE)>=min(size,k+b)]
    print('fully written blocks',len(data['completed']))
    r.atomic_json(state,data)
    r.STATE=log/'sync.json'
    r.SOURCE='modelscope';r.DIRECT=True
    r.OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    orig=r.public_url
    r.public_url=lambda *a:orig(*a).replace('MiniMax/MiniMax-H3/',m['repo_id']+'/')
    r.transfer(m,x,6,b,25534,size+25534)
lock.close()
subprocess.run([sys.executable,'-Bu',root/'workspace/h3/turbo/get.py'],check=True)
