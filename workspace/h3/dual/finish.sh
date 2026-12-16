#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
d=workspace/h3/dual
python3 -B "$d/report.py"
bash workspace/h3/longform/test.sh --dual
python3 -B "$d/guide.py"
envs/comfyui/bin/python -B workspace/storyboard/guide.py
python3 -B - <<'PY'
from pathlib import Path
import re
for p in [Path('docs/h3/COMFYUI.md'),Path('outputs/h3/experiments/dual-20261215/README.md')]:
    links=re.findall(r'\]\(([^)]+)\)',p.read_text())
    missing=[k for k in links if not k.startswith(('http','#')) and not (p.parent/k).exists()]
    assert not missing,missing
    print(p,len(links),'links OK')
assert 'dual-20261215' in Path('docs/h3/COMFYUI.html').read_text()
PY
date -u
