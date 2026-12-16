#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
w=workspace/h3/turbo2
log=logs/h3/longform
exec 8>locks/longform-trial.lock
flock -n 8
for idx in "$@"; do
  case "$idx" in
    20|21|20pair|21pair|25) python3 -B "$w"/ready.py RefTurbo4 ;;
    22|22b|23|24) python3 -B "$w"/ready.py FrameTurbo4 ;;
    *) exit 1 ;;
  esac
  echo "$(date -u) $idx"
  if [[ ! -f logs/comfy/accept-h3/$idx.submit.json ]];then
    stat -c %s logs/comfy/h3.log >"$log/$idx.offset"
    python3 -Bu tmp/comfy/accept.py "$idx"
  else
    python3 -Bu tmp/comfy/accept.py "$idx" poll
  fi
  if [[ ! -s "$log/$idx.events" ]];then
    tail -c +$((1+$(cat "$log/$idx.offset"))) logs/comfy/h3.log|tr '\r' '\n'|grep -E 'Video sampling params|OmniTiming|MiniMax H3 continuation window|MiniMax H3 encoding continuation prompt|MiniMax-H3 Turbo adapter|H3 startup|100%.*(4/4|8/8)' | cut -d'|' -f1 >"$log/$idx.events"
  fi
  python3 -B tmp/comfy/verify_job.py "$idx" >"$log/$idx.media"
  echo "$(date -u) $idx media ok"
done
