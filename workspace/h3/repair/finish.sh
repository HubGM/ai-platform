#!/usr/bin/env bash
set -euo pipefail
d=workspace/h3/repair
h=logs/comfy/accept-h3
for i in {1..600};do
 if test -s "$h/38.history.json"; then break; fi
 sleep 2
done
film=$(python3 -B -c "import json; print(json.load(open('$h/38.history.json'))['outputs']['4']['images'][0]['subfolder'])")
echo "$film" >logs/h3/repair/new.id
python3 -B "$d/check_retake.py" 38 |tee logs/h3/repair/verified.txt
python3 -B tmp/comfy/accept.py 39
python3 -B workspace/h3/vision/trial.py 36 36-reframe "$film"
python3 -B tmp/comfy/accept.py 40
