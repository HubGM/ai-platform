#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
umask 077
while tmux -f /dev/null -S "$PWD/tmp/comfy/tmux.sock" has-session -t '=h3-dual-test' 2>/dev/null; do
  bin/h3-preload Ref2VA --status
  bin/h3-long-status
  if grep -q '21pair begin' logs/h3/dual/test.log && [[ -s logs/h3/longform/21pair.offset ]] && tail -c +$(cat logs/h3/longform/21pair.offset) logs/comfy/h3.log | grep 'continuation window 1/12' >/dev/null; then break;fi
  sleep 75
done
