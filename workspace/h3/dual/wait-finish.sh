#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
umask 077
while tmux -f /dev/null -S "$PWD/tmp/comfy/tmux.sock" has-session -t '=h3-dual-test' 2>/dev/null;do sleep 10;done
tail -1 logs/h3/dual/test.log|grep '^exit 0 '
exec bash workspace/h3/dual/finish.sh
