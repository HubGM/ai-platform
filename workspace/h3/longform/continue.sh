#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
w=workspace/h3/longform
l=logs/h3/longform
exec 7>locks/longform-run.lock
flock -n 7
ui=$(tmux -f /dev/null -S "$PWD/tmp/comfy/tmux.sock" display-message -p -t '=personal-h3:' '#{pane_pid}')
current=$(grep -azE '^H3_GPU_GROUP=(numa0|numa1)$' /proc/$ui/environ |tr -d '\0'|cut -d= -f2)
[[ "$current" == numa0 || "$current" == numa1 ]]
switch_group(){
    if [[ "$1" != "$current" ]];then
        python3 -B -c "import sys;sys.path.insert(0,'tmp/comfy');from check import call;assert not any(call('/api/queue').values())"
        if ss -ltnH 'sport = :8091'|grep -q .;then exit 1;fi
        bin/h3-comfy stop
        bin/h3-comfy start "$1"
        current=$1
    fi
}
if [[ ! -s $l/21.media ]];then
    group=$(python3 -Bu "$w/idle.py")
    switch_group "$group"
    date -u
    bash "$w/run.sh" 21
    python3 -B "$w/release.py" 21
fi
(
  bash tmp/comfy/long-play.sh 21 >"$l/21.playback" 2>&1 &
  player=$!
  envs/comfyui/bin/python -B "$w/validate.py" 21
  envs/comfyui/bin/python -B "$w/measure.py" 21
  wait "$player"
) &
a=$!
group=$(python3 -Bu "$w/idle.py")
wait "$a"
switch_group "$group"
date -u
bash "$w/review-fixed.sh" >"$l/review-fixed.log" 2>&1 &
b=$!
bash "$w/run.sh" 22 22b
python3 -B "$w/release-fixed.py" 22b
envs/comfyui/bin/python -B "$w/measure.py" 22 22b
wait "$b"
switch_group numa1
date -u
