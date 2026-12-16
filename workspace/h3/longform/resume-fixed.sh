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
archive_error(){
    for i in 22 22b; do
        f=logs/comfy/accept-h3/$i
        if [[ -s $f.history.json ]] && python3 -B -c "import json,sys;sys.exit(json.load(open('$f.history.json'))['status']['status_str']!='error')"; then
            dst=$l/attempt-$i-$(date -u +%Y%m%dT%H%M%SZ)
            mkdir "$dst"
            for g in "$f.submit.json" "$f.history.json" "$l/$i.offset" "$l/$i.events" "$l/$i-samples.csv"; do if [[ -e "$g" ]];then mv "$g" "$dst/";fi;done
        fi
    done
}
for attempt in {1..4};do
    archive_error
    group=$(python3 -Bu "$w/idle.py")
    switch_group "$group"
    date -u
    n=$(wc -l <"$l/guard.log")
    keys=(22 22b)
    if [[ -s "$l/22.media" ]];then keys=(22b);fi
    if bash "$w/run.sh" "${keys[@]}";then break;fi
    if (( $(wc -l <"$l/guard.log")<=n ));then exit 1;fi
    echo "yielded $attempt"
done
test -s "$l/22b.media"
bash "$w/review-fixed.sh" >"$l/review-fixed.log" 2>&1 &
play=$!
if [[ $(grep -c 'OmniTiming' "$l/22b.events") -eq 3 ]];then python3 -B "$w/release-fixed.py" 22b;fi
envs/comfyui/bin/python -B "$w/measure.py" 22 22b
wait "$play"
switch_group numa1
date -u
