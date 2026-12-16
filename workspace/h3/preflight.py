import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('--require-model', action='store_true')
parser.add_argument('--gpus', default='0,1,3,4')
args = parser.parse_args()
root = Path(os.environ['AI_PLATFORM_ROOT']).resolve()
assert os.stat(root).st_dev != os.stat('/').st_dev, 'Platform must use the data disk'
for name in ['HF_HOME', 'HF_HUB_CACHE', 'UV_CACHE_DIR', 'PIP_CACHE_DIR', 'TMPDIR',
             'TORCH_HOME', 'TORCH_EXTENSIONS_DIR', 'TRITON_CACHE_DIR', 'CUDA_CACHE_PATH',
             'VLLM_CACHE_ROOT', 'XDG_CACHE_HOME']:
    path = Path(os.environ[name]).resolve()
    assert path.is_relative_to(root), (name, str(path))
    path.mkdir(parents=True, exist_ok=True)
    assert os.stat(path).st_dev != os.stat('/').st_dev, (name, 'system disk')
available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))) * 1024
assert available >= 200 * 2**30, 'H3 requires at least 200 GiB available host RAM'
for command in ['ffmpeg', 'ffprobe', 'numactl', 'vllm']:
    assert shutil.which(command), ('Missing binary', command)
if args.require_model:
    status = json.loads((root / 'logs/setup/model-download-status.json').read_text())
    assert status['state'] == 'complete', 'Model download/hash verification is incomplete'
    assert (root / 'models/MiniMax-H3/FL2VA/model_index.json').is_file()
gpus = set(map(int, args.gpus.split(',')))
query = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu',
                                  '--format=csv,noheader,nounits'], text=True)
uuids = set()
for row in csv.reader(query.splitlines()):
    if int(row[0]) in gpus:
        uuids.add(row[1].strip())
        assert int(row[2]) < 100 and int(row[3]) < 5, ('GPU busy', row)
assert len(uuids) == len(gpus), 'Unknown or duplicated GPU selection'
apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                 '--format=csv,noheader'], text=True)
for row in csv.reader(apps.splitlines()):
    assert row[0].strip() not in uuids, ('GPU already has a process', row)
print(json.dumps({'status': 'PASS', 'data_root': str(root),
                  'available_RAM_GiB': available / 2**30,
                  'selected_gpus': sorted(gpus), 'model_required': args.require_model}, indent=2))
