"""CPU-only, per-user JSON cache for the E11 BF16 research replay."""
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile

SCHEMA = 1
MAX_BYTES = 1 << 20
SHA = re.compile(r'[0-9a-f]{64}')
ENV = dict(task='FL2VA', adapter='FrameTurbo4', dtype='bfloat16', numa=0,
           order=[0, 3, 1, 4], tp=2, sp=2, ring=1, nccl='default')


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _digest(value):
    return hashlib.sha256(_encode(value)).hexdigest()


def _versions(root):
    # Read wheel metadata only. Importing torch or vLLM could initialize CUDA.
    paths = [str(root/'envs'/name/'lib/python3.12/site-packages') for name in ('h3-research', 'h3')]
    required = {'torch', 'vllm', 'vllm-omni', 'triton'}
    prefixes = ('nvidia-cuda-', 'nvidia-nccl-', 'nvidia-cudnn-', 'nvidia-cublas')
    versions = {}
    for dist in importlib.metadata.distributions(path=paths):
        name = (dist.name or '').lower().replace('_', '-')
        if name in required or name == 'cuda-toolkit' or name.startswith(prefixes):
            if not dist.version or versions.setdefault(name, dist.version) != dist.version:
                raise ValueError('missing or conflicting package version for '+name)
    if (not required <= versions.keys() or not any(n.startswith('nvidia-cuda-runtime') for n in versions)
            or not any(n.startswith('nvidia-nccl-') for n in versions)):
        raise ValueError('incomplete H3 environment')
    return versions


def fingerprint(root: Path, sources: dict[str, str], gpus: str, topology: str) -> str:
    """Bind the supplied ordered GPU snapshot and verified worker source hashes to this install."""
    if (not isinstance(sources, dict) or not sources
            or any(not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not SHA.fullmatch(v)
                   for k, v in sources.items())
            or any(not isinstance(text, str) or not text.strip() for text in (gpus, topology))):
        raise ValueError('invalid E11 sources or hardware snapshot')
    model = json.loads((root/'logs/setup/model-download-status.json').read_text())
    adapter = json.loads((root/'logs/h3/turbo2/FrameTurbo4.verified.json').read_text())
    if (model.get('state') != 'complete' or model.get('all_hashes_verified') is not True
            or not model.get('revision') or adapter.get('sha256_verified') is not True
            or adapter.get('hash_verified') is not True or not SHA.fullmatch(adapter.get('sha256', ''))):
        raise ValueError('unverified model or adapter')
    return _digest(dict(schema=SCHEMA, environment=ENV, packages=_versions(root), sources=sources,
                        model=model['revision'], adapter=adapter['sha256'], gpus=gpus, topology=topology))


def _document(key, entries):
    if not isinstance(key, str) or not SHA.fullmatch(key) or type(entries) is not dict or not entries:
        raise ValueError('expected SHA256 cache key and entries')
    for n, row in entries.items():
        if (type(n) is not int or not 32 <= n <= 1048576 or n % 32
                or type(row) is not dict or set(row) != {'chunks', 'reuse', 'median_ms', 'baseline_ms'}
                or type(row['chunks']) is not int or row['chunks'] not in (1, 2, 4, 8)
                or type(row['reuse']) is not bool or (row['chunks'] == 1 and row['reuse'])):
            raise ValueError('invalid token count or E11 schedule')
        for name in ('median_ms', 'baseline_ms'):
            ms = row[name]
            if type(ms) is not float or not math.isfinite(ms) or not 0 < ms <= 60000:
                raise ValueError('invalid E11 timing')
    body = dict(schema=SCHEMA, key=key, entries={str(n): row for n, row in entries.items()})
    data = _encode(dict(**body, checksum=_digest(body))) + b'\n'
    if len(data) > MAX_BYTES:
        raise ValueError('oversized E11 cache')
    return data


def save(path: Path, key: str, entries: dict[int, dict]) -> None:
    """Replace a complete cache only after validating and flushing its private temporary file."""
    data = _document(key, entries)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.e11-')
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def load(path: Path, key: str) -> dict[int, dict]:
    """Treat malformed, stale or non-private snapshots as misses. Never run cached code."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_mode & 0o077 or not 0 < info.st_size <= MAX_BYTES):
                return {}
            data = stream.read(MAX_BYTES+1)
        obj = json.loads(data)
        if not isinstance(obj, dict) or not isinstance(obj.get('entries'), dict):
            return {}
        entries = {int(k): v for k, v in obj['entries'].items()}
        # Regenerating the exact bytes checks key, schema, checksum, types and all keys,
        # including duplicate fields or noncanonical decimal token strings.
        return entries if data == _document(key, entries) else {}
    except (OSError, TypeError, ValueError, OverflowError, RecursionError):
        return {}
