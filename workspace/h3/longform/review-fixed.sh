#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
umask 077
log=logs/h3/longform
for i in 22 22b;do
   for n in $(seq 1 750);do
      if [[ -s "$log/$i.media" ]] && python3 -B -c "import json;json.load(open('$log/$i.media'))" 2>/dev/null;then break;fi
      if [[ -s "logs/comfy/accept-h3/$i.history.json" ]];then
        python3 -B -c "import json;assert json.load(open('logs/comfy/accept-h3/$i.history.json'))['status']['status_str']=='success'"
      fi
      sleep 5
   done
   test -s "$log/$i.media"
   bash tmp/comfy/long-play.sh "$i" >"$log/$i.playback" 2>&1
   grep -c "status': 'ended'" "$log/$i.playback"
done
