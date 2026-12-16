#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
d=workspace/h3/minute
for n in {1..700};do
  if [[ -s logs/h3/longform/29.media ]] && python3 -B -c 'import json;assert json.load(open("logs/h3/longform/29.media"))["status"]=="success"' 2>/dev/null;then break;fi
  if [[ -s logs/comfy/accept-h3/29.history.json ]];then
    python3 -B -c 'import json;assert json.load(open("logs/comfy/accept-h3/29.history.json"))["status"]["status_str"]=="success"'
  fi
  sleep 3
done
envs/comfyui/bin/python -B "$d/measure.py"
python3 -B "$d/build.py"
bash "$d/test_view.sh"
date -u
