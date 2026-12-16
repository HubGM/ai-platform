"""Resume the pinned model download after transient network failures."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/lfs1/users/chyan/ai-platform')
lock = (ROOT / 'locks/model-download.lock').open('w')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
process_file = ROOT / 'logs/setup/model-download-process.json'
status_file = ROOT / 'logs/setup/model-download-status.json'


def alive(pid):
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
        return stat.split(') ', 1)[1][0] != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


initial = json.loads(process_file.read_text())
while alive(initial['pid']):
    time.sleep(30)
for attempt in range(1, 7):
    state = json.loads(status_file.read_text())
    if state['state'] == 'complete':
        raise SystemExit(0)
    env = os.environ.copy()
    env.update(HF_HUB_DISABLE_XET='1', HF_HUB_DOWNLOAD_TIMEOUT='120', HF_HUB_ETAG_TIMEOUT='60')
    command = [str(ROOT / 'bin/with-platform-env'), str(ROOT / 'envs/tools/bin/python'),
               '-u', str(ROOT / 'workspace/h3/download_fl2va.py')]
    with (ROOT / 'logs/setup/model-download.log').open('a') as out:
        out.write(f'\nSUPERVISED_RESUME attempt={attempt} epoch={time.time()}\n')
        out.flush()
        proc = subprocess.Popen(command, env=env, stdout=out, stderr=subprocess.STDOUT)
        process_file.write_text(json.dumps({'pid': proc.pid, 'command': command,
                                           'started_epoch': time.time(), 'attempt': attempt}, indent=2))
        code = proc.wait()
    if code == 0:
        raise SystemExit(0)
    time.sleep(60)
state = json.loads(status_file.read_text())
state.update(state='failed', error='Network/download/verification failed after six supervised retries; see model-download.log')
status_file.write_text(json.dumps(state, indent=2))
raise SystemExit(1)
