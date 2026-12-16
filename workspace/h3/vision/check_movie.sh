#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1
id="$1"
bin/h3-review film "$id" |tee "logs/h3/vision/$id.txt"
envs/comfyui/bin/python -B workspace/h3/vision/test_scale.py "$id" > "logs/h3/vision/$id.scale"
grep '^[46] ' "logs/h3/vision/$id.scale"
