"""Download only the pinned FL2VA partition to the verified data filesystem."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from huggingface_hub import snapshot_download

ROOT = Path(os.environ['AI_PLATFORM_ROOT']).resolve()
MANIFEST = ROOT / 'logs/setup/model-manifest.json'
DEST = ROOT / 'models/MiniMax-H3'
STATUS = ROOT / 'logs/setup/model-download-status.json'


def status(**values):
    STATUS.write_text(json.dumps({'updated_epoch': time.time(), **values}, indent=2))


def main():
    assert os.stat(ROOT).st_dev != os.stat('/').st_dev, 'Data disk required'
    manifest = json.loads(MANIFEST.read_text())
    required = sum(x.get('size', 0) for x in manifest['files'])
    assert shutil.disk_usage(DEST).free > required + 30 * 2**30, 'Insufficient disk space'
    status(state='downloading', revision=manifest['revision'], expected_bytes=required)
    snapshot_download(repo_id=manifest['repo_id'], revision=manifest['revision'],
                      allow_patterns=[x['rfilename'] for x in manifest['files']],
                      local_dir=DEST, max_workers=4)
    status(state='verifying', revision=manifest['revision'], expected_bytes=required)
    verified = []
    for entry in manifest['files']:
        file = DEST / entry['rfilename']
        assert file.is_file(), file
        assert file.stat().st_size == entry['size'], (file, 'size mismatch')
        expected = entry.get('lfs', {}).get('sha256')
        digest = hashlib.sha256()
        if expected:
            with file.open('rb') as stream:
                while chunk := stream.read(16 * 1024**2):
                    digest.update(chunk)
            assert digest.hexdigest() == expected, (file, 'SHA256 mismatch')
        verified.append({'file': entry['rfilename'], 'bytes': file.stat().st_size,
                         'sha256': digest.hexdigest() if expected else None,
                         'sha256_verified': bool(expected)})
    (ROOT / 'logs/setup/model-verified-files.json').write_text(json.dumps(verified, indent=2))
    status(state='complete', revision=manifest['revision'], expected_bytes=required,
           verified_files=len(verified), verified_bytes=sum(x['bytes'] for x in verified))
    print('DOWNLOAD_AND_VERIFICATION_COMPLETE', len(verified), required, flush=True)


if __name__ == '__main__':
    main()
