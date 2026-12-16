#!/bin/bash
set -eu
export FONTCONFIG_FILE="$PWD/tmp/comfy/fonts.conf"
export TMPDIR="$PWD/tmp/comfy" XDG_CACHE_HOME="$PWD/tmp/comfy/cache" XDG_CONFIG_HOME="$PWD/tmp/comfy/config"
export PLAYWRIGHT_BROWSERS_PATH="$PWD/tmp/comfy/browsers"
export LD_LIBRARY_PATH="$PWD/tmp/comfy/browser-libs/usr/lib/x86_64-linux-gnu"
exec tmp/comfy/ui-check/bin/python -u -B workspace/h3/director/import_scene.py "$@"
