#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
umask 077
log=logs/h3/longform
w=workspace/h3/longform
for i in $(seq 1 480); do
    if [[ -s $log/21.metrics.json && -s $log/21.playback ]] && [[ $(grep -c "'status': 'ended'" "$log/21.playback") == 2 ]];then break;fi
    sleep 5
done
test -s "$log/21.metrics.json"
[[ $(grep -c "'status': 'ended'" "$log/21.playback") == 2 ]]
python3 -B -c "import sys;sys.path.insert(0,'tmp/comfy');from check import call;assert not any(call('/api/queue').values())"
if ss -ltnH 'sport = :8091'|grep -q .;then exit 1;fi
bin/h3-comfy stop
python3 -B "$w"/install-fixed.py
bin/h3-comfy start
bash tmp/comfy/fixed-test.sh >"$log/fixed-browser.log" 2>&1
grep '^test 22 ' "$log/fixed-browser.log"
bash "$w/run.sh" 22 22b
python3 -B "$w/release-fixed.py" 22b
