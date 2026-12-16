#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
d=workspace/h3/cast
log=logs/h3/longform
for idx in 26 27;do
  for i in {1..420};do
    if [[ -s "$log/$idx.media" ]] && python3 -B -c "import json;assert json.load(open('$log/$idx.media'))['status']=='success'" 2>/dev/null;then break;fi
    if [[ -s logs/comfy/accept-h3/$idx.history.json ]];then
      python3 -B -c "import json;assert json.load(open('logs/comfy/accept-h3/$idx.history.json'))['status']['status_str']=='success'"
    fi
    sleep 2
  done
  envs/comfyui/bin/python -B "$d/measure.py" "$idx"
done
for j in {1..80};do
  if [[ $(grep -c "status': 'ended'" "$log/27.playback" 2>/dev/null || true) == 2 ]];then break;fi
  sleep 2
done
envs/comfyui/bin/python -B "$d/measure.py" 26cut
python3 -B "$d/build.py"
bash "$d/test_view.sh"
date -u
