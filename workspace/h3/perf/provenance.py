"""Record model, hardware and script provenance without collecting the environment."""
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def save(folder, data, devices='5,6,8,9'):
    scripts = folder/'scripts'
    inputs = folder/'inputs'
    scripts.mkdir(exist_ok=True)
    inputs.mkdir(exist_ok=True)
    files = {}
    for src in [*Path(__file__).resolve().parent.glob('*.py'),Path(__file__).with_name('report.html'),ROOT/'bin/h3-perf',
                ROOT/'bin/with-platform-env',ROOT/'bin/h3-frame4-mode',ROOT/'workspace/h3/serve_fl2va_4gpu.sh',
                ROOT/'workspace/h3/preflight.py']:
        shutil.copyfile(src, scripts/src.name)
        files[src.name] = hashlib.sha256(src.read_bytes()).hexdigest()
    for _, file, image, _, _ in data:
        (inputs/Path(file).name).write_bytes(image)
    shutil.copyfile(ROOT/'logs/h3/turbo2/FrameTurbo4.verified.json',inputs/'FrameTurbo4.verified.json')
    model = json.loads((ROOT/'logs/setup/model-download-status.json').read_text())
    packages = ROOT/'envs/h3/lib/python3.12/site-packages'
    versions = {d.name:d.version for d in importlib.metadata.distributions(path=[str(packages)])
                if d.name and d.name.lower().startswith(('torch','vllm','nvidia-nccl','nvidia-cudnn','triton'))}
    info = dict(model_revision=model['revision'], packages=versions, scripts_sha256=files)
    (folder/'versions.json').write_text(json.dumps(info,indent=2))
    gpu = subprocess.check_output(['nvidia-smi','-i',devices,
          '--query-gpu=index,name,uuid,pci.bus_id,memory.total,power.limit,driver_version','--format=csv'])
    (folder/'gpus.csv').write_bytes(gpu)
    (folder/'topology.txt').write_bytes(subprocess.check_output(['nvidia-smi','topo','-m']))
