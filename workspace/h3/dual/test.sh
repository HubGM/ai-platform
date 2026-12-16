#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
w=workspace/h3/longform
d=workspace/h3/dual
l=logs/h3/dual
exec 7>locks/h3-pair-long.lock
flock -n 7
trap 'echo "exit $? $(date -u)"' EXIT
for k in {1..180};do
    if grep -q 'Ref2VA done' "$l/preload-transformer.log";then break;fi
    sleep 5
done
grep -q 'Ref2VA done' "$l/preload-transformer.log"
if ! grep -qs 'Ref2VA done' "$l/preload-encoder.log";then
    ionice -c 3 nice -n 15 python3 -B "$d/preload.py" Ref2VA video_vae audio_vae text_encoder >"$l/preload-encoder.log"
fi
date -u
python3 -B workspace/h3/turbo2/ready.py RefTurbo4 --full
pids=()
for i in 20pair 21pair;do
    if [[ ! -s logs/h3/longform/$i.media ]];then
        if [[ ! -e logs/comfy/accept-h3/$i.submit.json ]];then
            python3 -B -c "import sys;sys.path.insert(0,'tmp/comfy');from check import call;assert not any(call('/api/queue').values())"
            test -z "$(ss -ltnH 'sport = :8091')"
            bin/with-platform-env python -B workspace/h3/preflight.py --require-model --gpus 8,9
        fi
        echo "$i begin $(date -u)"
        bash "$w/run.sh" "$i"
        python3 -B "$w/release.py" "$i"
        echo "$i released $(date -u)"
    fi
    bash "$d/verify.sh" "$i" >"$l/$i.check" 2>&1 &
    pids+=($!)
done
for pid in "${pids[@]}";do wait "$pid";done
