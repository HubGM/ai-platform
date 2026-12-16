#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
w=workspace/h3/turbo2
c=workspace/comfy/ComfyUI-0.48.0
d=$c/custom_nodes/h3_storyboard
for f in "$c"/h3_local.py "$d"/__init__.py workspace/h3/serve_fl2va_4gpu.sh bin/h3-comfy; do cmp "$w/before/$(basename "$f")" "$f"; done
test ! -e "$d"/turbo2.py
python3 -B -c "import sys;sys.path.insert(0,'tmp/comfy');from check import call;assert not any(call('/api/queue').values())"
if ss -ltnH 'sport = :8091' |grep -q .;then echo "H3 still loaded";exit 1;fi
bin/h3-comfy stop
install -m 600 "$w"/turbo2.py "$d"/turbo2.py
install -m 600 "$w"/__init__.py.new "$d"/__init__.py
install -m 600 "$w"/h3_local.py.new "$c"/h3_local.py
install -m 700 "$w"/serve_fl2va_4gpu.sh.new workspace/h3/serve_fl2va_4gpu.sh
install -m 700 "$w"/h3-comfy.new bin/h3-comfy
bin/h3-comfy start lab0123
