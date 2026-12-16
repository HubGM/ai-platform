"""Optional fast LAN transfer of later, exact Ref2VA shards to this project."""
from pathlib import Path
import os,json,time,hashlib,sys,re,shutil,tempfile,fcntl
os.umask(0o077)
root=Path(__file__).resolve().parents[2]
meta=root/'logs/setup/ref2va'
dest=root/'models/MiniMax-H3/Ref2VA/transformer'
inbox=root/'workspace/h3/ref-inbox'
lock=(root/'locks/ref2va-inbox.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert dest.stat().st_dev==inbox.stat().st_dev==root.stat().st_dev!=Path('/').stat().st_dev
m=json.loads((meta/'manifest.json').read_text())
entries={Path(x['rfilename']).name:x for x in m['files'] if re.fullmatch(r'Ref2VA/transformer/model-\d{5}-of-00013\.safetensors',x['rfilename'])}
assert len(entries)==13
def eligible(e):
    s=json.loads((meta/'status.json').read_text())
    f=dest/Path(e['rfilename']).name
    return (s['state']=='downloading' and s['file']<e['rfilename'] and not f.exists()
            and not f.with_name(f.name+'.range-part').exists())
def publish(src,e):
    if src.is_symlink() or not src.is_file() or src.stat().st_size!=e['size'] or not eligible(e):return
    if shutil.disk_usage(dest).free<e['size']+40*2**30:raise OSError('low space')
    with tempfile.NamedTemporaryFile(dir=dest,prefix='.incoming-') as tmp:
        sha=hashlib.sha256()
        with src.open('rb') as inp:
            while block:=inp.read(8*2**20):
                sha.update(block)
                tmp.write(block)
        tmp.flush()
        os.fsync(tmp.fileno())
        if sha.hexdigest()!=e['lfs']['sha256']:
            print('rejected',src.name,flush=True)
            return
        if eligible(e):
            os.link(tmp.name,dest/src.name)
            print('verified and published',src.name,flush=True)
def scan(seen):
    for name,e in sorted(entries.items(),reverse=True):
        src=inbox/name
        if not src.is_file() or src.is_symlink():continue
        k=(name,src.stat().st_mtime_ns,src.stat().st_size)
        if k not in seen and eligible(e):
            publish(src,e)
            seen.add(k)
if __name__=='__main__':
    if '--list' in sys.argv:
        for name,e in sorted(entries.items(),reverse=True):
            if eligible(e):print(name,e['lfs']['sha256'],'https://huggingface.co/'+m['repo_id']+'/resolve/'+m['revision']+'/'+e['rfilename'])
    else:
        seen=set()
        end=time.time()+24*3600
        while time.time()<end:
            if json.loads((meta/'status.json').read_text())['state']=='complete':break
            scan(seen)
            if '--watch' not in sys.argv:break
            time.sleep(30)
