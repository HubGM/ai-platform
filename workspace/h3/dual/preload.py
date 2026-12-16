"""Warm local H3 weight files sequentially. No pinning, copying, or GPU context."""
import argparse
import ctypes
import datetime
import fcntl
import json
import mmap
import os
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[3]
GROUPS = ('transformer', 'video_vae', 'audio_vae', 'text_encoder')
PAGE = os.sysconf('SC_PAGE_SIZE')
CHUNK = 8 * 1024**2
GiB = 1024**3
mincore = ctypes.CDLL(None, use_errno=True).mincore
mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte))
mincore.restype = ctypes.c_int


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def available():
    with open('/proc/meminfo') as f:
        return int(next(line for line in f if line.startswith('MemAvailable:')).split()[1]) * 1024


def paths(base, group):
    folder = base / group
    files = sorted(folder.rglob('*.safetensors'))
    if group == 'text_encoder':
        # This H3 build retains decoder layers 0..49 and the visual encoder.
        index = json.loads((folder / 'model.safetensors.index.json').read_text())['weight_map']
        needed = set()
        for key, file in index.items():
            match = re.match(r'model.language_model.layers\.(\d+)\.', key)
            if not match or int(match[1]) < 50:
                needed.add(file)
        files = [p for p in files if p.name in needed]
        if len(files) != len(needed):
            raise RuntimeError('Text encoder shards missing')
    if not files:
        raise FileNotFoundError(folder)
    for file in files:
        if not file.resolve().is_relative_to(base) or file.stat().st_dev != ROOT.stat().st_dev:
            raise ValueError(file)
        yield file


def residency(file, size):
    with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
        vector = (ctypes.c_ubyte * ((size + PAGE - 1) // PAGE))()
        ptr = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        if mincore(ptr, size, vector):
            raise OSError(ctypes.get_errno(), 'mincore')
        return bytes(vector)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=['Ref2VA', 'FL2VA'])
    parser.add_argument('groups', nargs='*')
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args()
    groups = args.groups or GROUPS
    if not set(groups).issubset(GROUPS):
        parser.error('Unknown weight group')
    base = ROOT / 'models/MiniMax-H3' / args.model
    if base.resolve() != base or base.stat().st_dev == Path('/').stat().st_dev:
        raise RuntimeError('Expected model on project data disk')
    if not args.status:
        lock = (ROOT / 'locks/h3-preload.lock').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another H3 preload is active. Use --status to inspect.')
    buffer = memoryview(bytearray(CHUNK))
    start = time.monotonic()
    total = loaded = hot = 0
    print(now(), args.model, 'begin', flush=True)
    for group in groups:
        size_group = hot_group = 0
        for path in paths(base, group):
            began = time.monotonic()
            with path.open('rb', buffering=0) as f:
                size = os.fstat(f.fileno()).st_size
                pages = residency(f, size)
                cached = min(size, pages.count(1) * PAGE)
                hot_group += cached
                size_group += size
                if not args.status:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
                    for pos in range(0, size, CHUNK):
                        count = min(size - pos, CHUNK)
                        block = pages[pos//PAGE:(pos+count+PAGE-1)//PAGE]
                        if block.count(1) == len(block):
                            continue
                        if available() < 256 * GiB:
                            raise SystemExit('Low available host memory, stopping preload')
                        f.seek(pos)
                        if f.readinto(buffer[:count]) != count:
                            raise OSError('Short read: ' + str(path))
                        loaded += count
            if not args.status:
                print(now(), group, path.name, size, round(time.monotonic()-began, 2),
                      round((total+size_group)/GiB, 2), flush=True)
        total += size_group
        hot += hot_group
        if args.status:
            print(f'{group}: {hot_group/GiB:.1f} / {size_group/GiB:.1f} GiB')
    print(now(), args.model, 'status' if args.status else 'done', total,
          round(time.monotonic()-start, 2), 'initial_cached_bytes', hot, 'read_bytes', loaded, flush=True)


if __name__ == '__main__':
    main()
