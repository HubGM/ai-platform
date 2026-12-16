#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
log=logs/h3/turbo2
for i in "$@";do
  [[ ! -f "$log/$i.checked.json" ]] || continue
  [[ -s "$log/$i.media" ]]
  if [[ $i == 1[23]b || $i == 1[89] ]]; then
    python3 -B tmp/comfy/turbo2-frames.py "$i" >"$log/$i.ssim"
  fi
  bash tmp/comfy/play-jobs.sh "$i" >"$log/$i.playback" 2>&1
  envs/comfyui/bin/python -B workspace/h3/turbo2/verify.py "$i"
done
