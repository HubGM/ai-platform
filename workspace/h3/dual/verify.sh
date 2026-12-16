#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
umask 077
w=workspace/h3/longform
l=logs/h3/longform
i=$1
case "$i" in 20pair|21pair) ;; *) exit 2;; esac
bash tmp/comfy/long-play.sh "$i" > "$l/$i.playback" 2>&1 &
player=$!
envs/comfyui/bin/python -B "$w/validate.py" "$i"
envs/comfyui/bin/python -B "$w/measure.py" "$i"
wait "$player"
[[ $(grep -c "status': 'ended'" "$l/$i.playback") -eq 2 ]]
