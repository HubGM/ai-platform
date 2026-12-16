#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
umask 077
for idx in "$@"; do
  if [[ "$idx" == 14 ]]; then
    python3 -B tmp/comfy/turbo-short.py
  else
    python3 -B tmp/comfy/verify_job.py "$idx" >"logs/h3/accel/$idx.media.json"
    python3 -B tmp/comfy/turbo-frames.py "$idx"
  fi
done
