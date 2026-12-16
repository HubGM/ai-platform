"""Run the resumable Range downloader with bounded whole-job retries."""
import fcntl
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import urllib.request

ROOT = Path('/lfs1/users/chyan/ai-platform')
STOP = threading.Event()


def atomic_json(path, data):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, indent=2))
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', choices=['huggingface', 'modelscope'], default='huggingface')
    parser.add_argument('--direct', action='store_true')
    args = parser.parse_args()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if args.direct else urllib.request.build_opener()
    health_url = ('https://modelscope.cn/api/v1/models/MiniMax/MiniMax-H3/repo/files?Revision=master&Recursive=false'
                  if args.source == 'modelscope' else 'https://huggingface.co/api/models/MiniMaxAI/MiniMax-H3')
    lock = (ROOT / 'locks/model-range-supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = ROOT / 'logs/setup/model-download-status.json'
    process_path = ROOT / 'logs/setup/model-download-process.json'
    log_path = ROOT / 'logs/setup/model-download-ranges.log'
    started = time.time()
    attempt = 0
    stalled_attempts = 0
    best_verified = 0
    # Network outages must not consume the transfer retry budget. A bounded
    # 48-hour recovery window covers the observed slow link without spinning.
    while time.time() - started < 48 * 3600 and stalled_attempts < 8:
        if STOP.is_set():
            return 130
        if state_path.exists() and json.loads(state_path.read_text()).get('state') == 'complete':
            return 0
        try:
            with opener.open(health_url, timeout=20) as response:
                response.read(1)
        except Exception as exc:
            state = json.loads(state_path.read_text()) if state_path.exists() else {}
            reason = getattr(exc, 'reason', None)
            state.update(state='waiting_for_network', updated_epoch=time.time(),
                         supervisor_attempts_exhausted=False,
                         network_error={'class': type(exc).__name__,
                                        'reason_class': type(reason).__name__,
                                        'errno': getattr(reason, 'errno', None)},
                         next_retry_epoch=time.time() + 60)
            atomic_json(state_path, state)
            STOP.wait(60)
            continue
        attempt += 1
        command = [str(ROOT / 'bin/with-platform-env'), str(ROOT / 'envs/tools/bin/python'),
                   '-u', str(ROOT / 'workspace/h3/download_ranges.py'),
                   '--workers', '16', '--block-mib', '32']
        command += ['--source', args.source]
        if args.direct:
            command.append('--direct')
        with log_path.open('a') as out:
            out.write(json.dumps({'event': 'supervised_range_resume', 'attempt': attempt, 'epoch': time.time()}) + '\n')
            out.flush()
            child = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT)
            atomic_json(process_path, {'pid': child.pid, 'supervisor_pid': os.getpid(), 'command': command,
                                      'started_epoch': time.time(), 'attempt': attempt,
                                      'transport': 'HTTPS Range 32MiB blocks, 16 workers', 'data_disk_only': True,
                                      'source': args.source, 'direct': args.direct})
            while child.poll() is None:
                if STOP.wait(1):
                    child.terminate()
                    try:
                        child.wait(timeout=75)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                    return 130
        state = json.loads(state_path.read_text())
        if child.returncode == 0 and state.get('state') == 'complete':
            return 0
        if state.get('state') in ('interrupted', 'complete'):
            return child.returncode or 1
        # Hash/manifest/identity failures need inspection, not blind retries.
        if state.get('error', {}).get('class') not in ('RuntimeError', 'TimeoutError', 'URLError', 'ConnectionResetError', 'IncompleteRead'):
            return child.returncode or 1
        # Count consecutive failed attempts without newly verified files.
        verified = state.get('verified_bytes', 0)
        if verified > best_verified:
            best_verified = verified
            stalled_attempts = 0
        else:
            stalled_attempts += 1
        state.update(state='retry_wait', supervisor_attempt=attempt,
                     stalled_attempts=stalled_attempts,
                     next_retry_epoch=time.time() + 60, updated_epoch=time.time())
        atomic_json(state_path, state)
        STOP.wait(60)
    state = json.loads(state_path.read_text())
    state.update(state='failed', supervisor_attempts_exhausted=True, updated_epoch=time.time())
    atomic_json(state_path, state)
    return 1


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: STOP.set())
    signal.signal(signal.SIGINT, lambda *_: STOP.set())
    raise SystemExit(main())
