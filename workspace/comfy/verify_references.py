"""Validate saved reference connections and compare a driven audio envelope."""
import numpy as np
import sys, subprocess, json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[1]
def probe(path):
    return json.loads(subprocess.check_output([root/'bin/ffprobe','-v','error','-of','json','-show_entries','stream=codec_type,codec_name,sample_rate,width,height,duration,channels',path]))['streams']
def waveform(path):
    return np.frombuffer(subprocess.check_output([root/'bin/ffmpeg','-nostdin','-v','error','-i',path,'-vn','-ac','1','-ar','16000','-f','f32le','-']),dtype='<f4').astype('float64')
def compare(src,dest):
    x,y=map(waveform,(src,dest))
    n=min(len(x),len(y))//320
    def envelope(w):
        return np.sqrt(np.mean(w[:320*n].reshape(n,320)**2,axis=1))
    a,b=envelope(x),envelope(y)
    corr=float(np.corrcoef(a,b)[0,1])
    return dict(sample_rate_hz=16000,window_ms=20,windows=n,rms_envelope_pearson=corr,source_loudest_window_s=float(np.argmax(a))*.02,output_loudest_window_s=float(np.argmax(b))*.02)
def validate(idx):
    log=root/'logs/comfy/accept-h3'
    validation=json.loads((log/(idx+'.acceptance.json')).read_text())
    folder=Path(validation['folder'])
    job=json.loads((folder/'api.json').read_text())['prompt']
    saved=json.loads((here/(idx+'-api.json')).read_text())['prompt']
    graph=json.loads((log.parent/(idx+'-browser.json')).read_text())
    assert set(job)==set(saved)==set(graph)
    for k,v in job.items():
        for d in [graph,saved]:
            args=d[k]['inputs'].copy()
            if v['class_type']=='LoadVideo' and args.get('video-preview')=='': args.pop('video-preview')
            assert args==v['inputs'] and d[k]['class_type']==v['class_type']
    ports=job['6']['inputs']
    assert job['3']['inputs']['references']==['6',0]
    assert set(ports)==({'image_1','image_2'} if idx=='05' else {'video_1','audio_1'})
    mode=job['2']['inputs']['audio_mode']
    assert mode==('native' if idx=='05' else 'lock_source')
    inputs={}
    for name,(node,_) in ports.items():
        file=here/'input'/next(iter(job[node]['inputs'].values()))
        assert file.is_file() and file.resolve().parent==(here/'input').resolve()
        streams=probe(file)
        inputs[name]=dict(file=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),streams=streams)
    evidence=dict(browser_parameters_checked=True,source_files=inputs,audio_mode=mode)
    if idx=='06':
        assert [s['codec_type'] for s in inputs['video_1']['streams']]==['video']
        assert [s['codec_type'] for s in inputs['audio_1']['streams']]==['audio']
        src=here/'input'/inputs['audio_1']['file']
        evidence['driving_audio_vs_output']=compare(src,folder/'h3.mp4')
    (folder/'references.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2,allow_nan=False))
    print(idx,folder.name,validation['elapsed_seconds'],evidence.get('driving_audio_vs_output',''))
if __name__=='__main__':
    for idx in sys.argv[1:]: validate(idx)
