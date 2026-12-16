"""Pinned public HF snapshot via bounded, resumable HTTPS Range requests.

All model content, temporary files, metadata and logs remain on the data disk.
The long-lived urllib URLs are official public resolve URLs. Redirected signed
URLs are never persisted or printed. Each block must have an exact Content-Range;
files become visible at their final path only after manifest hash verification.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path('/lfs1/users/chyan/ai-platform').resolve()
MANIFEST = ROOT / 'logs/setup/model-manifest.json'
DEST = ROOT / 'models/MiniMax-H3'
STATE = ROOT / 'logs/setup/model-download-status.json'
STOP = threading.Event()
GUARD = threading.Lock()
LIVE = {}
SOURCE = 'huggingface'
DIRECT = False
OPENER = urllib.request.build_opener()


def atomic_json(path, value):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2))
    os.replace(temp, path)


def safe_error(exc):
    # Exception text can contain redirected temporary signed URLs. Log typed
    # causes and numeric error codes, never request URLs or exception text.
    result = {'class': type(exc).__name__, 'http_status': getattr(exc, 'code', None)}
    reason = getattr(exc, 'reason', None)
    if reason is not None:
        result['reason_class'] = type(reason).__name__
        result['errno'] = getattr(reason, 'errno', None)
    if hasattr(exc, 'transport_error'):
        result['transport_error'] = exc.transport_error
    return result


def hashes(file, entry):
    if not file.is_file() or file.stat().st_size != entry['size']:
        return None
    sha256 = hashlib.sha256()
    git = hashlib.sha1(f"blob {entry['size']}\0".encode())
    with file.open('rb') as stream:
        while chunk := stream.read(16 * 1024**2):
            sha256.update(chunk)
            git.update(chunk)
    expected = entry.get('lfs', {}).get('sha256')
    passed = sha256.hexdigest() == expected if expected else git.hexdigest() == entry['blobId']
    if not passed:
        return None
    return {'file': entry['rfilename'], 'bytes': entry['size'],
            'sha256': sha256.hexdigest(), 'sha256_verified': bool(expected),
            'git_blob_sha1_verified': not bool(expected), 'hash_verified': True}


def public_url(manifest, entry, start=None, end=None):
    if SOURCE == 'modelscope':
        base = 'https://modelscope.cn/models/MiniMax/MiniMax-H3/resolve/master/'
    else:
        base = 'https://huggingface.co/' + manifest['repo_id'] + '/resolve/' + manifest['revision'] + '/'
    base += urllib.parse.quote(entry['rfilename'], safe='/')
    query = {'download': 'true'}
    if start is not None:
        # Distinct public resolve request for each range avoids stale range cache.
        query['range_start'] = str(start)
        query['range_end'] = str(end)
    return base + '?' + urllib.parse.urlencode(query)


def fetch_block(manifest, entry, fd, index, block_size, attempts=12):
    start = index * block_size
    end = min(entry['size'], start + block_size) - 1
    total = end - start + 1
    for attempt in range(attempts):
        if STOP.is_set():
            raise RuntimeError('download stopped')
        request = urllib.request.Request(public_url(manifest, entry, start, end),
                                        headers={'Range': f'bytes={start}-{end}',
                                                 'Accept-Encoding': 'identity',
                                                 'User-Agent': 'ai-platform-pinned-range/1.0'})
        try:
            with OPENER.open(request, timeout=60) as response:
                actual = response.headers.get('Content-Range', '')
                match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', actual)
                exact_range = response.status == 206 and match and tuple(map(int, match.groups())) == (start, end, entry['size'])
                exact_whole = response.status == 200 and start == 0 and total == entry['size'] and response.headers.get('Content-Length') in (None, str(total))
                if not (exact_range or exact_whole):
                    raise ValueError('unexpected range response')
                if response.headers.get('Content-Encoding', 'identity') not in ('identity', ''):
                    raise ValueError('unexpected encoded response')
                count = 0
                while count < total:
                    if STOP.is_set():
                        raise RuntimeError('download stopped')
                    data = response.read(min(1024**2, total - count))
                    if not data:
                        raise EOFError('short range response')
                    written = 0
                    while written < len(data):
                        n = os.pwrite(fd, data[written:], start + count + written)
                        if n <= 0:
                            raise OSError('short pwrite')
                        written += n
                    count += len(data)
                    with GUARD:
                        LIVE[index] = count
                if response.read(1):
                    raise ValueError('overlong range response')
            return index
        except Exception as exc:
            with GUARD:
                LIVE[index] = 0
            print(json.dumps({'event': 'range_retry', 'file': entry['rfilename'],
                              'block': index, 'attempt': attempt + 1,
                              **safe_error(exc)}), flush=True)
            if STOP.is_set() or attempt + 1 == attempts:
                failure = RuntimeError(f"Range failed: {entry['rfilename']} block {index}")
                failure.transport_error = safe_error(exc)
                raise failure from None
            delay = min(60, 2 ** min(attempt, 5))
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                delay = max(delay, int(exc.headers.get('Retry-After', '60')) if exc.headers.get('Retry-After', '').isdigit() else 60)
            STOP.wait(delay)


def transfer(manifest, entry, workers, block_size, verified_bytes, expected_bytes):
    final = DEST / entry['rfilename']
    final.parent.mkdir(parents=True, exist_ok=True)
    partial = final.with_name(final.name + '.range-part')
    meta_path = final.with_name(final.name + '.range-state.json')
    expected_hash = entry.get('lfs', {}).get('sha256') or entry['blobId']
    identity = {'revision': manifest['revision'], 'bytes': entry['size'],
                'expected_hash': expected_hash, 'block_size': block_size}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if any(meta.get(k) != v for k, v in identity.items()):
            raise ValueError('existing partial has different download identity')
        if not partial.is_file():
            raise ValueError('partial metadata exists without partial content')
    else:
        meta = {**identity, 'completed': []}
        candidates = []
        expected_sha = entry.get('lfs', {}).get('sha256')
        old = DEST / '.cache/huggingface/download' / Path(entry['rfilename']).parent
        if expected_sha and old.exists():
            candidates = [p for p in old.glob(f'*.{expected_sha}.*.incomplete')
                          if p.is_file() and p.stat().st_size <= entry['size']]
        if candidates:
            source = max(candidates, key=lambda p: p.stat().st_size)
            shutil.copyfile(source, partial)
            length = source.stat().st_size
            meta['completed'] = list(range(length // block_size))
            meta['imported_prefix_bytes'] = length
            print(json.dumps({'event': 'import_prefix', 'file': entry['rfilename'], 'bytes': length}), flush=True)
        with partial.open('ab') as stream:
            stream.truncate(entry['size'])
        atomic_json(meta_path, meta)
    count = (entry['size'] + block_size - 1) // block_size
    done = set(meta['completed'])
    if not done.issubset(set(range(count))):
        raise ValueError('invalid completed block metadata')
    with GUARD:
        LIVE.clear()
    started = time.monotonic()
    initial = sum(min(block_size, entry['size'] - k * block_size) for k in done)
    last = 0
    with partial.open('r+b', buffering=0) as stream, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_block, manifest, entry, stream.fileno(), i, block_size): i
                   for i in range(count) if i not in done}
        while futures:
            if STOP.is_set():
                for future in futures:
                    future.cancel()
                raise RuntimeError('download stopped')
            completed = [future for future in futures if future.done()]
            for future in completed:
                index = future.result()
                os.fsync(stream.fileno())
                done.add(index)
                meta['completed'] = sorted(done)
                atomic_json(meta_path, meta)
                with GUARD:
                    LIVE.pop(index, None)
                del futures[future]
            if time.monotonic() - last >= 5:
                last = time.monotonic()
                persisted = sum(min(block_size, entry['size'] - k * block_size) for k in done)
                with GUARD:
                    in_flight = sum(LIVE.values())
                elapsed = time.monotonic() - started
                status = {'updated_epoch': time.time(), 'state': 'downloading',
                          'revision': manifest['revision'], 'expected_bytes': expected_bytes,
                          'verified_bytes': verified_bytes, 'file': entry['rfilename'],
                          'file_bytes': entry['size'], 'file_checkpoint_bytes': persisted,
                          'file_in_flight_bytes': in_flight, 'workers': workers,
                          'transport': 'HTTPS Range', 'new_transfer_MiB_s': max(0, persisted + in_flight - initial) / max(elapsed, .001) / 2**20}
                status.update(source=SOURCE, direct=DIRECT,
                              verification_manifest='original pinned Hugging Face SHA256/Git blob hashes')
                atomic_json(STATE, status)
                print(json.dumps({'event': 'progress', **status}), flush=True)
            STOP.wait(.2)
    atomic_json(STATE, {'updated_epoch': time.time(), 'state': 'verifying',
                        'revision': manifest['revision'], 'expected_bytes': expected_bytes,
                        'verified_bytes': verified_bytes, 'file': entry['rfilename']})
    checked = hashes(partial, entry)
    if not checked:
        raise ValueError(f"Final hash check failed: {entry['rfilename']}")
    os.replace(partial, final)
    meta_path.unlink()
    print(json.dumps({'event': 'file_verified', 'file': entry['rfilename'],
                      'bytes': entry['size'], 'seconds': time.monotonic() - started,
                      'new_transfer_bytes': entry['size'] - initial}), flush=True)
    return checked


def main():
    global SOURCE, DIRECT, OPENER
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--block-mib', type=int, default=32)
    parser.add_argument('--only', help='One manifest path for a full-file transport trial')
    parser.add_argument('--source', choices=['huggingface', 'modelscope'], default='huggingface')
    parser.add_argument('--direct', action='store_true')
    args = parser.parse_args()
    SOURCE, DIRECT = args.source, args.direct
    OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({})) if DIRECT else urllib.request.build_opener()
    if args.workers < 1 or args.workers > 16 or args.block_mib < 1 or args.block_mib > 64:
        parser.error('workers must be 1..16 and block size 1..64MiB')
    assert ROOT.stat().st_dev != Path('/').stat().st_dev, 'Data disk required'
    lock = (ROOT / 'locks/model-download.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads(MANIFEST.read_text())
    required = sum(entry['size'] for entry in manifest['files'])
    assert shutil.disk_usage(DEST).free > required + 30 * 2**30
    selected = [entry for entry in manifest['files'] if not args.only or entry['rfilename'] == args.only]
    if not selected:
        raise ValueError('Requested file is not in pinned manifest')
    verified = []
    started = time.time()
    try:
        for entry in selected:
            relative = Path(entry['rfilename'])
            assert not relative.is_absolute() and '..' not in relative.parts
            result = hashes(DEST / relative, entry)
            if not result:
                result = transfer(manifest, entry, args.workers, args.block_mib * 2**20,
                                  sum(x['bytes'] for x in verified), required)
            verified.append(result)
            if not args.only:
                atomic_json(ROOT / 'logs/setup/model-verified-files.json', verified)
        complete = not args.only and len(verified) == len(manifest['files'])
        atomic_json(STATE, {'updated_epoch': time.time(), 'state': 'complete' if complete else 'trial_complete',
                           'revision': manifest['revision'], 'expected_bytes': required,
                           'verified_files': len(verified), 'verified_bytes': sum(x['bytes'] for x in verified),
                           'all_hashes_verified': all(x['hash_verified'] for x in verified),
                           'transport': 'HTTPS Range', 'source': SOURCE, 'direct': DIRECT,
                           'seconds': time.time() - started})
        print(json.dumps({'event': 'download_complete' if complete else 'trial_complete',
                          'files': len(verified), 'seconds': time.time() - started}), flush=True)
    except BaseException as exc:
        atomic_json(STATE, {'updated_epoch': time.time(), 'state': 'interrupted' if STOP.is_set() else 'failed',
                           'revision': manifest['revision'], 'expected_bytes': required,
                           'verified_files': len(verified), 'verified_bytes': sum(x['bytes'] for x in verified),
                           'error': safe_error(exc), 'transport': 'HTTPS Range'})
        print(json.dumps({'event': 'stopped', **safe_error(exc)}), flush=True)
        return 1
    return 0


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: STOP.set())
    signal.signal(signal.SIGINT, lambda *_: STOP.set())
    raise SystemExit(main())
