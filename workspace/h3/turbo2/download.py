from ready import *
import os,urllib.request,fcntl,shutil
sys.path.insert(0,str(root/'workspace/h3'))
import download_ranges as r
os.umask(0o077)

src=root/'logs/h3/accel'
meta=json.loads((src/'lightx2v.json').read_text())
ms=json.loads((src/'ms.json').read_text())['Data']['Files']
assert base.resolve()==base and base.stat().st_dev==root.stat().st_dev!=Path('/').stat().st_dev
assert shutil.disk_usage(base).free>35*2**30
assert meta['sha']==revision and meta['id']=='lightx2v/Minimax-h3-Turbo'
r.DEST=base
direct=urllib.request.build_opener(urllib.request.ProxyHandler({}))
r.SOURCE='modelscope'
r.DIRECT=True
r.OPENER=direct
orig=r.public_url
r.public_url=lambda *a:orig(*a).replace('MiniMax/MiniMax-H3/',meta['id']+'/')

for key,(name,sha) in adapters.items():
    if len(sys.argv)>1 and key not in sys.argv[1:]: continue
    lock=(root/'locks'/('turbo2-'+key+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    r.STATE=log/(key+'.sync.json')
    x=next(i for i in meta['siblings'] if i['rfilename']==name)
    assert sha==x['lfs']['sha256']==next(i['Sha256'] for i in ms if i['Path']==name)
    dest=base/name
    assert dest.resolve()==dest
    checkfile=r.hashes(dest,x)
    if not checkfile:
        assert not dest.exists()
        checkfile=r.transfer(dict(repo_id=meta['id'],revision=revision,files=[x]),x,14,8*2**20,0,x['size'])
    assert checkfile['sha256']==sha
    r.atomic_json(log/(key+'.verified.json'),dict(**checkfile,revision=revision,mtime_ns=dest.stat().st_mtime_ns))
    print(check(key))
    r.atomic_json(r.STATE,dict(state='complete',revision=revision))
