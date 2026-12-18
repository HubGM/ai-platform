"""CPU replay of already downloaded H3 MP4s through the actual ComfyUI save node."""
import argparse
from dataclasses import dataclass
import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
import tempfile
import time
import types

ROOT = Path(__file__).resolve().parents[3]
MODES = ('original', 'native')


def check(condition, name):
    if not condition:
        raise ValueError(name)


def worker(mode):
    ui = ROOT/'workspace/comfy/ComfyUI-0.48.0'
    sys.path[:0] = [str(ui), str(ui/'custom_nodes'), str(ui/'custom_nodes/ComfyUI-vLLM-Omni')]
    import comfy.cli_args
    comfy.cli_args.args.cpu = True
    import comfy_api.latest
    import folder_paths
    import torch
    # These nodes require just the project root. No running service or key needed.
    sys.modules['h3_local'] = types.SimpleNamespace(ROOT=ROOT)
    from comfyui_vllm_omni.utils.format import bytes_to_video, H3NativeVideo
    from h3_save import SaveH3
    torch.set_num_threads(4)
    original = mode=='original'
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp', prefix='perf-save-') as dest:
        folder_paths.set_output_directory(dest)
        for line in sys.stdin:
            job = json.loads(line)
            payload = Path(job['file']).read_bytes()
            gc.collect()
            t0 = time.perf_counter()
            if original:
                clip = bytes_to_video(payload)
                clip.h3_native_mp4 = payload
            else:
                clip = H3NativeVideo(payload)
            t1 = time.perf_counter()
            result = SaveH3().save(clip)
            t2 = time.perf_counter()
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
            name = result['ui']['images'][0]
            folder = Path(dest)/name['subfolder']
            check((folder/'h3.mp4').read_bytes()==payload, 'native MP4 mismatch')
            check(original or '_decoded' not in vars(clip), 'unexpected tensor conversion')
            response = dict(mode=mode, conversion_ms=round(1000*(t1-t0),3),
                            save_ms=round(1000*(t2-t1),3), elapsed_ms=round(1000*(t2-t0),3),
                            peak_rss_mib=round(peak,2), preview_hash=hashlib.sha256((folder/name['filename']).read_bytes()).hexdigest())
            if job.get('verify'):
                components = clip.get_components()
                audio = components.audio
                def digest(tensor):
                    return hashlib.sha256(memoryview(tensor.contiguous().numpy())).hexdigest()
                response['signature'] = [clip.get_dimensions(), clip.get_frame_count(), str(clip.get_frame_rate()),
                                         clip.get_duration(),digest(components.images),
                                         [audio['sample_rate'],digest(audio['waveform'])] if audio else None]
                check(components.images.data_ptr()==clip.get_components().images.data_ptr(), 'decoder did not cache')
                del components, audio
            del clip, payload
            print('RESULT '+json.dumps(response), flush=True)


@dataclass
class Child:
    mode: str
    def __post_init__(self):
        self.proc = subprocess.Popen([sys.executable,'-I','-B',__file__,'--worker',self.mode],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    def sample(self,file,verify=False):
        print(json.dumps(dict(file=str(file),verify=verify)),file=self.proc.stdin,flush=True)
        for line in self.proc.stdout:
            if line.startswith('RESULT '):
                return json.loads(line[7:])
        raise RuntimeError(f'{self.mode} worker exited')
    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=60)


def main(files,rounds):
    check(ROOT.stat().st_dev!=Path('/').stat().st_dev, 'use the project data disk')
    for src in files:
        check(src.is_file() and src.suffix.lower()=='.mp4',src)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT/'outputs/h3/experiments'/('save-'+stamp)
    out.mkdir(mode=0o700)
    print(out,flush=True)
    clients = []
    rows = []
    try:
        for mode in MODES:
            clients.append(Child(mode))
        for c in clients:
            c.sample(files[0])  # full warmup, not timed
        for n in range(rounds):
            for i,file in enumerate(files):
                pair = []
                for c in clients[::(-1 if (i+n)%2 else 1)]:
                    rec = c.sample(file)
                    pair.append(rec.pop('preview_hash'))
                    rec.update(shot=i+1,iteration=n+1)
                    rows.append(rec)
                    print(rec,flush=True)
                check(pair[0]==pair[1], 'different preview MP4')
        # Materialize tensors only after all timing and memory measurements.
        for file in files:
            a,b = [c.sample(file,True) for c in clients]
            check(a['signature']==b['signature'], 'component mismatch')
    finally:
        for c in clients:
            c.close()
    metrics = {}
    for mode in MODES:
        selected = [r for r in rows if r['mode']==mode]
        metrics[mode] = {key:median(r[key] for r in selected) for key in ('elapsed_ms','conversion_ms','save_ms')}
        metrics[mode]['peak_rss_mib'] = max(r['peak_rss_mib'] for r in selected)
    summary = dict(rounds=rounds, shots=len(files), metrics=metrics, rows=rows, components_equal=True,
                   raw_equal=True, preview_equal=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(metrics)


if __name__=='__main__':
    os.umask(0o077)
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
                      MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',choices=MODES,help=argparse.SUPPRESS)
    parser.add_argument('--rounds',type=int,default=3)
    parser.add_argument('files',nargs='*',type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    elif not args.files or args.rounds<1:
        parser.error('provide at least one MP4 and a positive --rounds count')
    else:
        main(args.files,args.rounds)
