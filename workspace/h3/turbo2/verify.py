from ready import *
import re,hashlib,ast
sys.path.insert(0,str(root/'workspace/comfy'))
from verify_references import compare
work=root/'workspace/comfy'
jobs=root/'logs/comfy/accept-h3'
read=lambda p:json.loads(p.read_text())
for i in sys.argv[1:]:
    raw=read(jobs/f'{i}.acceptance.json')
    clip=raw['clips']['h3.mp4']
    path=Path(raw['folder'])
    p=read(path/'api.json')['prompt']
    b=read(root/'logs/comfy'/f'{i}-browser.json') if (root/'logs/comfy'/f'{i}-browser.json').exists() else read(root/'logs/comfy'/f'{i[:2]}-browser.json')
    for k,item in b.items():
        if item['class_type']=='LoadVideo':item['inputs'].pop('video-preview',None)
        assert p[k]['class_type']==item['class_type'] and p[k]['inputs']==item['inputs'],(i,k)
    assert int(clip['video']['nb_frames'])==124
    assert all(v['download_checked'] and v['decoded'] and v['levels']['LUFS']>-60 for v in raw['clips'].values())
    fields=p['3']['inputs']
    steps=4 if i.endswith('q') or i in ['18','19'] else 8
    src={k:hashlib.sha256((work/'input'/next(iter(n['inputs'].values()))).read_bytes()).hexdigest() for k,n in p.items() if n['class_type'] in ('LoadImage','LoadVideo','LoadAudio')}
    info={'index':i,'sources':src,'seed':fields['seed'],'prompt':fields['prompt'],'steps':steps,'elapsed':raw['elapsed_seconds'],'folder':str(path),'lufs':clip['levels']['LUFS']}
    events=(log/f'{i}.events').read_text()
    assert re.findall(r'Video sampling params: steps=(\d+).*?seed=(\d+)',events)==[(str(steps),str(fields['seed']))]
    times=re.findall(r'OmniTiming.*engine=([0-9.]+)s',events)
    assert len(times)==1
    info.update(engine=float(times[0]),cold='H3 startup' in events)
    if info['cold']:
        assert 'lab0123' in events and events.count('MiniMax-H3 Turbo adapter')==4
        assert events.count(f'{steps} denoiser forwards')==4
    if i.startswith('17'):
        drive=work/'input'/p['7']['inputs']['audio']
        info['sound']=compare(drive,path/'h3.mp4')
        assert info['sound']['rms_envelope_pearson']>.9
    if 'frames' in raw:info['ssim']={k:v['ssim'] for k,v in raw['frames'].items() if v['conditioned']}
    pb=(log/(i+'.playback')).read_text().splitlines()
    results=[ast.literal_eval(line.split(' ',1)[1]) for line in pb if line.startswith('h3')]
    assert len(results)==2 and all(r['status']=='ended' and r['frames']>110 and r['audioPeak']>.001 for r in results),results
    info['playback']=results
    (log/f'{i}.checked.json').write_text(json.dumps(info,indent=2,ensure_ascii=False,allow_nan=False))
    print(i,info['elapsed'],info['engine'],info.get('ssim',{}),info.get('sound',{}))
