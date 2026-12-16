#!/bin/bash
# Apply the longer startup deadline to this user's CPU UI once, when idle.
set -euo pipefail
cd "$(dirname "$0")/../../.."
ui=$(tmux -f /dev/null -S "$PWD/tmp/comfy/tmux.sock" display-message -p -t '=personal-h3:' '#{pane_pid}')
if [[ workspace/comfy/ComfyUI-0.48.0/h3_local.py -nt /proc/$ui ]];then
    python3 -B -c "import sys;sys.path.insert(0,'tmp/comfy');from check import call;assert not any(call('/api/queue').values())"
    if ss -ltnH 'sport = :8091'|grep -q .;then exit 1;fi
    group=$(grep -azE '^H3_GPU_GROUP=(numa0|numa1|pair89)$' /proc/$ui/environ |tr -d '\0'|cut -d= -f2)
    [[ "$group" == numa0 || "$group" == numa1 || "$group" == pair89 ]]
    bin/h3-comfy stop
    bin/h3-comfy start "$group"
fi
