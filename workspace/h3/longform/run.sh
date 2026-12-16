#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
log=logs/h3/longform
if [[ "$1" == 22 ]];then bash workspace/h3/longform/reload.sh;fi
selection=
ui_pid=$(tmux -f /dev/null -S "$PWD/tmp/comfy/tmux.sock" display-message -p -t '=personal-h3:' '#{pane_pid}' || true)
[[ -n "$ui_pid" ]]
case $(grep -az '^H3_GPU_GROUP=' "/proc/$ui_pid/environ"|tr -d '\0') in
 H3_GPU_GROUP=numa0) selection=0,1,3,4 ;;
 H3_GPU_GROUP=numa1) selection=5,6,8,9 ;;
 H3_GPU_GROUP=pair89) selection=8,9 ;;
 *) exit 1 ;;
esac
if [[ $1 == *pair && $selection != 8,9 ]];then echo 'Expected GPU 8,9' >&2;exit 1;fi
nvidia-smi -i "$selection" --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw,temperature.gpu --format=csv,nounits -l 3 >"$log/$1-samples.csv" &
monitor=$!
python3 -Bu workspace/h3/longform/watch.py "$ui_pid" "$selection" "$@" >>"$log/guard.log" 2>&1 &
watcher=$!
trap 'kill "$monitor" "$watcher" 2>/dev/null || true' EXIT
bash workspace/h3/longform/trial.sh "$@" >>"$log/trial.log" 2>&1
