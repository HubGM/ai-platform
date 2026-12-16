#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
w=workspace/h3/turbo2
log=logs/h3/turbo2
exec 7>locks/turbo2-chain.lock
flock -n 7
deadline=$((SECONDS+7200))
while ((SECONDS<deadline));do
  for profile in RefTurbo8 RefTurbo4 FrameTurbo4; do
    case "$profile" in
      RefTurbo8) group=(15 16 17);;
      RefTurbo4) group=(15q 16q 17q);;
      FrameTurbo4) group=(18 19);;
    esac
    [[ -f "$log/$profile.verified.json" && ! -f "$log/$profile.passed" ]] || continue
    echo "$(date -u) $profile validation starting"
    bash "$w/trial.sh" "${group[@]}"
    python3 -B "$w/release.py" "${group[-1]}"
    bash "$w/media.sh" "${group[@]}"
    date -u >"$log/$profile.passed"
  done
  if [[ -s "$log/RefTurbo8.passed" && -s "$log/RefTurbo4.passed" && -s "$log/FrameTurbo4.passed" ]];then exit 0;fi
  sleep 15
done
exit 1
