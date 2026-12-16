#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
python3 -B workspace/h3/turbo/ready.py --full
for i in 12 13 14; do
  if [[ -e "logs/comfy/accept-h3/$i.submit.json" ]]; then
    python3 -Bu tmp/comfy/accept.py "$i" poll
  else
    date -u
    python3 -Bu tmp/comfy/accept.py "$i"
  fi
done
