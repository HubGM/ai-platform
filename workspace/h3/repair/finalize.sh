#!/usr/bin/env bash
set -euo pipefail
d=workspace/h3/repair
h=logs/comfy/accept-h3
for i in {1..300}; do
  if test -s "$h/40.history.json";then break;fi
  sleep 2
done
folder=$(python3 -B -c "import json;print(json.load(open('$h/40.history.json'))['outputs']['2']['images'][0]['subfolder'].split('/')[-1])")
echo "$folder" >logs/h3/repair/compare.id
cat "outputs/h3/comfyui/comparisons/$folder/summary.txt"
bash "$d/test_compare.sh" "$folder"
python3 -B "$d/publish.py"
for id in 38 39 40; do
  bash "$d/sidebar.sh" "$id" >logs/h3/repair/sidebar"$id".log 2>&1 || { tail -20 logs/h3/repair/sidebar"$id".log;exit 1; }
  grep 'validated' logs/h3/repair/sidebar"$id".log
done
