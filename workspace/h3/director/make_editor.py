import base64,hashlib,json,os,subprocess,sys
from pathlib import Path

root=Path(__file__).resolve().parents[3]
def read(file):
    return json.loads(file.read_text())
def create(path):
    if (path!=path.resolve() or path.parent.parent!=root/'outputs/h3/comfyui/storyboards' or
            path.stat().st_dev!=root.stat().st_dev or path.stat().st_dev==Path('/').stat().st_dev):
        raise ValueError('请使用项目盘中的工作流')
    folder=path.parent
    data=read(folder/'direction.json')
    meta=read(folder/'board.json')
    graph=read(path)
    def fields(node,index):
        val=next(n['widgets_values'][index] for n in graph['nodes'] if n['id']==node)
        return [p.strip() for line in val.splitlines() for p in line.split('|')]
    images=fields(2,2)
    actions=fields(3,2)
    frames=[]
    for i,h in enumerate(x for scene in meta['scenes'] for x in scene['images']):
        src=folder/f'frame-{i+1:02}.png'
        if src.is_symlink() or hashlib.sha256(src.read_bytes()).hexdigest()!=h:raise ValueError('分镜校验失败')
        jpg=subprocess.check_output([root/'bin/ffmpeg','-v','error','-nostdin','-i',src,'-vf','scale=672:384','-frames:v','1','-q:v','2','-f','image2pipe','-c:v','mjpeg','-'])
        frames.append('data:image/jpeg;base64,'+base64.b64encode(jpg).decode())
    if len(frames)!=len(images) or len(actions)!=len(images) or len(images)!=3*len(meta['scenes']):
        raise ValueError('镜头数错误')
    obj=dict(graph=graph,images=images,actions=actions,name=meta['name'],folder=folder.name,
             frames=frames,count=len(meta['scenes']),story=data['request']['story'])
    encoded=json.dumps(obj,ensure_ascii=False).replace('<',r'\u003c')
    output=Path(__file__).with_name('editor.html').read_text().replace('__DATA__',encoded)
    dest=folder/'editor.html'
    if dest.exists():
        if dest.is_symlink() or dest.read_text()!=output:raise ValueError('保留已存在的编辑页，未覆盖')
    else:
        with dest.open('x') as f:f.write(output)
    print(dest)
if __name__=='__main__':
    os.umask(0o077)
    create(Path(sys.argv[1]))
