"""Record only launch settings that identify the four workers' benchmark conditions."""
from pathlib import Path
import json
import os
import subprocess
import time

ALLOW = ('NCCL_P2P_LEVEL','NCCL_P2P_DISABLE','NCCL_SHM_DISABLE','NCCL_ALGO','NCCL_PROTO',
         'NCCL_DEBUG','NCCL_DEBUG_SUBSYS','CUDA_VISIBLE_DEVICES','CUDA_DEVICE_ORDER')


def capture(folder):
    root = Path(folder)
    conf = json.loads((root/'config.json').read_text())
    rank = json.loads((root/'rank.json').read_text())
    result = []
    for item in rank['workers']:
        folder = Path('/proc')/str(item['pid'])
        if folder.stat().st_uid != os.getuid() or os.getpgid(item['pid']) != conf['pid']:
            raise ValueError('worker owner or process group mismatch')
        raw = (folder/'environ').read_bytes().split(b'\0')
        values = {}
        for key in ALLOW:
            prefix = (key+'=').encode()
            values[key] = next((v[len(prefix):].decode() for v in raw if v.startswith(prefix)), None)
        for key in ('NCCL_P2P_DISABLE','NCCL_SHM_DISABLE','NCCL_ALGO','NCCL_PROTO'):
            if values[key] is not None:
                raise ValueError(key)
        if values['NCCL_P2P_LEVEL'] != (None if conf['policy']=='default' else 'LOC'):
            raise ValueError('worker NCCL policy mismatch')
        if values['CUDA_VISIBLE_DEVICES'] != conf['order'] or values['CUDA_DEVICE_ORDER'] != 'PCI_BUS_ID':
            raise ValueError('worker GPU order mismatch')
        result.append(dict(pid=item['pid'],gpu=item['index'],env=values))
    data = subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used',
                                    '--format=csv,nounits'],text=True,timeout=10)
    (root/'load_at_audit.csv').write_text(data)
    (root/'audit.json').write_text(json.dumps(dict(time=time.time(), workers=result),indent=2))


if __name__ == '__main__':
    import sys
    os.umask(0o077)
    capture(Path(sys.argv[1]))
