#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
i=$1
case "$i" in 23|24|25) ;; *) exit 2;;esac
w=workspace/h3/longform
l=logs/h3/longform
for n in {1..1200};do
   if [[ -s $l/$i.media ]] && python3 -B -c "import json;assert json.load(open('$l/$i.media'))['status']=='success'" 2>/dev/null;then break;fi
   if [[ -s logs/comfy/accept-h3/$i.history.json ]];then
      python3 -B -c "import json;assert json.load(open('logs/comfy/accept-h3/$i.history.json'))['status']['status_str']=='success'"
   fi
   sleep 3
done
test -s "$l/$i.media"
bash tmp/comfy/long-play.sh "$i" > "$l/$i.playback" 2>&1 &
player=$!
if [[ "$i" == 25 ]]; then
    envs/comfyui/bin/python -B "$w/validate.py" "$i"
else
    envs/comfyui/bin/python -B workspace/h3/steady/validate.py "$i"
fi
envs/comfyui/bin/python -B "$w/measure.py" "$i"
wait "$player"
[[ $(grep -c "status': 'ended'" "$l/$i.playback") -eq 2 ]]
echo "$i review OK"
