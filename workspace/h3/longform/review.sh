#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
umask 077
log=logs/h3/longform
for i in "$@";do
  echo "$(date -u) waiting for $i"
  for _ in $(seq 1 680); do
    if [[ -s "$log/$i.media" ]] && python3 -B -c "import json;json.load(open('$log/$i.media'))" 2>/dev/null;then break;fi
    if [[ -s "logs/comfy/accept-h3/$i.history.json" ]]; then
      python3 -B -c "import json;assert json.load(open('logs/comfy/accept-h3/$i.history.json'))['status']['status_str']=='success'"
    fi
    sleep 5
  done
  [[ -s "$log/$i.media" ]]
  if [[ "$i" == 21 ]];then python3 -B workspace/h3/longform/release.py 21;fi
  bash tmp/comfy/long-play.sh "$i" >"$log/$i.playback" 2>&1 &
  player=$!
  envs/comfyui/bin/python -B workspace/h3/longform/validate.py "$i"
  wait "$player"
  grep -c "status': 'ended'" "$log/$i.playback"
done
