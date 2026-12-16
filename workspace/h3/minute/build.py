from common import *
import base64
def url(kind,data):
    return 'data:'+kind+';base64,'+base64.b64encode(data).decode()
def build():
    data=read(out/'metrics.json')
    folder=Path(data['folder'])
    shots=read(folder/'shots.json')['shots']
    preview=folder/'h3-vscode.mp4'
    tmp=root/'tmp/storyboard/minute-proxy.mp4'
    if not tmp.exists() or tmp.stat().st_mtime<preview.stat().st_mtime:
        ff('-y','-i',preview,'-vf','scale=1008:576:flags=lanczos','-c:v','libx264','-preset','veryfast',
           '-threads','5','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart','-c:a','copy',tmp)
    context=dict(video=url('video/mp4',tmp.read_bytes()),shots=[])
    for i,shot in enumerate(shots):
        image=Path(data['board'])/f'frame-{i+1:02}.png'
        jpg=ff('-i',image,'-vf','scale=672:384:flags=lanczos','-frames:v','1','-q:v','2','-c:v','mjpeg','-f','image2pipe','-')
        context['shots'].append(dict(data['times'][i],prompt=shot['spec']['prompt'].splitlines()[-1],still=url('image/jpeg',jpg)))
    html=(here/'review.html').read_text().replace('__DATA__',json.dumps(context,ensure_ascii=False).replace('</','<\\/'))
    (out/'review.html').write_text(html)
    print('review.html',len(html))
if __name__=='__main__':build()
