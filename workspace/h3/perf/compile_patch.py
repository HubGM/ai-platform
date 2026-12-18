"""Build and check two process-local E3 copies of the pinned FL2VA block.

Both launches use the same single-module loader and import receipt. The
installed vllm_omni package and the normal application launcher are untouched.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
MODULE = 'vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks'
SOURCE = ROOT/'envs/h3/lib/python3.12/site-packages'/(MODULE.replace('.', '/')+'.py')
PIN = 'caa7acc5acb8be1ee71b8caa8be642527b3ce3f9347bbf020e1a2befe417e6cb'
BASE, GUARD = 'A-default', 'A-guard'
BEFORE = b'            reference_kv_layer_index=self.layer_index,\n'
AFTER = b'            reference_kv_layer_index=self.layer_index if reference_kv_state is not None else None,\n'

# Used only on the test server's private PYTHONPATH. Resolve every other
# import via the normal package, including the parent of minimax_h3_blocks.
LOADER = """import importlib.util
import sys
from pathlib import Path

class BlockFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == {module!r}:
            return importlib.util.spec_from_file_location(fullname, Path(__file__).with_name('minimax_h3_blocks.py'))

sys.meta_path.insert(0, BlockFinder())
""".format(module=MODULE)
RECEIPT = b"""

def _record_e3_import():
    import hashlib, os
    from pathlib import Path
    src = Path(__file__)
    src.with_name(str(os.getpid()) + '.sha256').write_text(hashlib.sha256(src.read_bytes()).hexdigest())

_record_e3_import()
"""


def source_for(variant, source):
    if variant not in (BASE, GUARD) or hashlib.sha256(source).hexdigest()!=PIN or source.count(BEFORE)!=1:
        raise ValueError('E3 requires the verified vLLM-Omni 0.34.0 block and an E3 variant')
    if variant==GUARD:
        source = source.replace(BEFORE, AFTER)
    return source+RECEIPT


def configure(folder, env):
    overlay = folder/'compile-overlay'
    payload = source_for(folder.name,SOURCE.read_bytes())
    compile(payload, MODULE, 'exec')
    overlay.mkdir(mode=0o700)
    (overlay/'minimax_h3_blocks.py').write_bytes(payload)
    (overlay/'sitecustomize.py').write_text(LOADER)
    for key in ('TORCH_LOGS','TORCHDYNAMO_VERBOSE','TORCHDYNAMO_DISABLE','TORCH_COMPILE_DISABLE'):
        env.pop(key,None)
    env.update(PYTHONPATH=str(overlay),PYTHONDONTWRITEBYTECODE='1')


def verify(folder):
    """Require a matching receipt for every physical GPU worker before sending a request."""
    overlay = folder/'compile-overlay'
    payload = source_for(folder.name,SOURCE.read_bytes())
    if ((overlay/'sitecustomize.py').read_text()!=LOADER or
            (overlay/'minimax_h3_blocks.py').read_bytes()!=payload):
        raise ValueError('unexpected compiler experiment source')
    digest = hashlib.sha256(payload).hexdigest()
    pids = {int(w['pid']) for w in json.loads((folder/'rank.json').read_text())['workers']}
    if len(pids)!=4 or any((overlay/f'{pid}.sha256').read_text()!=digest for pid in pids):
        raise ValueError('missing or invalid compiler experiment worker receipt')
    return digest


def launch_service(cmd):
    """Optional FrameTurbo4 launcher. Keep the original PID and GPU lock."""
    os.umask(0o077)
    logs = ROOT/'logs/h3'
    if (os.environ.get('H3_PARTITION')!='FrameTurbo4' or os.environ.get('H3_GPU_GROUP')!='numa0'
            or os.environ.get('H3_NCCL_PROFILE','default')!='default'
            or os.environ.get('CUDA_VISIBLE_DEVICES')!='0,3,1,4'
            or cmd[:6]!=['numactl','--cpunodebind=0','--membind=0','vllm','serve',
                         str(ROOT/'models/MiniMax-H3/FL2VA')]
            or '--enforce-eager' in cmd or Path(sys.prefix).resolve()!=ROOT/'envs/h3'
            or logs.resolve()!=logs or logs.stat().st_dev!=ROOT.stat().st_dev
            or ROOT.stat().st_dev==Path('/').stat().st_dev):
        raise RuntimeError('guard requires the local NUMA 0 FrameTurbo4 launcher')
    folder = Path(tempfile.mkdtemp(prefix='frame4-guard-',dir=logs))/GUARD
    folder.mkdir()
    env = dict(os.environ)
    configure(folder,env)
    print('FrameTurbo4 guard overlay',folder,flush=True)
    os.execvpe(cmd[0],cmd,env)


if __name__=='__main__':
    launch_service(sys.argv[1:])
